use candle_core::{quantized::QMatMul, DType, Module, Result, Tensor};
use candle_nn::Linear;

#[derive(Clone, Debug)]
pub struct QuantLinear {
    weight: QMatMul,
    bias: Option<Tensor>,
}

impl QuantLinear {
    pub fn new(weight: QMatMul, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }
}

#[derive(Clone, Debug)]
pub enum LinearLayer {
    Float(Linear),
    Quantized(QuantLinear),
}

impl LinearLayer {
    pub fn from_linear(linear: Linear) -> Self {
        Self::Float(linear)
    }

    pub fn from_quantized(weight: QMatMul, bias: Option<Tensor>) -> Self {
        Self::Quantized(QuantLinear::new(weight, bias))
    }
}

#[derive(Clone, Debug)]
pub enum OutputProjection {
    Tensor(Tensor),
    Quantized(QMatMul),
}

impl OutputProjection {
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = match self {
            Self::Tensor(weight) => {
                let xs = to_dtype_if_needed(xs, weight.dtype())?;
                xs.matmul(&weight.t()?)?
            }
            Self::Quantized(weight) => forward_qmatmul(weight, xs)?,
        };
        if ys.dtype() == DType::F32 {
            Ok(ys)
        } else {
            ys.to_dtype(DType::F32)
        }
    }
}

impl Module for QuantLinear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = forward_qmatmul(&self.weight, xs)?;
        let ys = match &self.bias {
            Some(bias) => {
                let ys = to_dtype_if_needed(&ys, bias.dtype())?;
                ys.broadcast_add(bias)?
            }
            None => ys,
        };
        if ys.dtype() == DType::F32 {
            Ok(ys)
        } else {
            ys.to_dtype(DType::F32)
        }
    }
}

impl Module for LinearLayer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Float(linear) => linear.forward(xs),
            Self::Quantized(linear) => linear.forward(xs),
        }
    }
}

fn forward_qmatmul(weight: &QMatMul, xs: &Tensor) -> Result<Tensor> {
    match weight {
        QMatMul::QTensor(_) => {
            let xs = to_dtype_if_needed(xs, DType::F32)?;
            let xs = metal_zero_offset(xs)?;
            weight.forward(&xs)
        }
        QMatMul::Tensor(tensor) => {
            let xs = to_dtype_if_needed(xs, tensor.dtype())?;
            weight.forward(&xs)
        }
        QMatMul::TensorF16(_) => {
            let xs = to_dtype_if_needed(xs, DType::F16)?;
            weight.forward(&xs)
        }
    }
}

/// Candle 0.10.2's Metal quantized matmul ignores the input's start offset when the
/// input has more than one row (the `mm` kernel path); the single-row `mv` path is fine.
/// A contiguous slice such as `x.narrow(0, start, len)` with `start > 0` then reads rows
/// from the start of the buffer instead. The encoder's windowed attention feeds such
/// slices to its q/k/v projections, so every 8 s window after the first was computed
/// from the first window's data. Copy offset inputs into a fresh buffer first.
fn metal_zero_offset(xs: Tensor) -> Result<Tensor> {
    if xs.device().is_metal() && xs.layout().start_offset() != 0 {
        xs.force_contiguous()
    } else {
        Ok(xs)
    }
}

fn to_dtype_if_needed(xs: &Tensor, dtype: DType) -> Result<Tensor> {
    if xs.dtype() == dtype {
        Ok(xs.clone())
    } else {
        xs.to_dtype(dtype)
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::*;
    use candle_core::{
        quantized::{GgmlDType, QTensor},
        Device, Module,
    };

    #[test]
    fn metal_qmatmul_matches_cpu_on_offset_slice() -> Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        let (k, n, rows) = (256, 64, 32);
        let w = Tensor::randn(0f32, 1.0, (n, k), &Device::Cpu)?;
        let x = Tensor::randn(0f32, 1.0, (rows, k), &Device::Cpu)?;
        let q_cpu = QMatMul::from_qtensor(QTensor::quantize(&w, GgmlDType::Q8_0)?)?;
        let q_metal =
            QMatMul::from_qtensor(QTensor::quantize(&w.to_device(&metal)?, GgmlDType::Q8_0)?)?;
        let x_metal = x.to_device(&metal)?;
        for (start, len) in [(0, 8), (16, 8), (31, 1)] {
            let expected = q_cpu.forward(&x.narrow(0, start, len)?)?;
            let got = forward_qmatmul(&q_metal, &x_metal.narrow(0, start, len)?)?
                .to_device(&Device::Cpu)?;
            let diff = (expected - got)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1.0, "narrow({start}, {len}): max diff {diff}");
        }
        Ok(())
    }
}
