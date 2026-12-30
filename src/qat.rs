//! Weight-only quantization-aware training for this exact deployment pack.
//! Master weights and Adam moments are FP32. Forward and backward use rounded
//! weights. We pass their gradients unchanged to the master (identity STE).
use crate::{
    export::{self, Quantizer},
    learn::Scope,
    model::Weights,
};
use anyhow::Result;
use std::{borrow::Cow, collections::BTreeMap};

pub struct Qat {
    trainable: BTreeMap<String, Quantizer>,
    frozen: Weights,
}

impl Qat {
    pub fn new(enabled: bool, w: &Weights, scope: Scope) -> Result<Self> {
        let mut trainable = BTreeMap::new();
        let mut frozen = Weights::new();
        if enabled {
            for (name, quantizer) in export::quantizers(w)? {
                if scope.trains(&name) {
                    trainable.insert(name, quantizer);
                } else {
                    let simulated = quantizer.simulate(&w[&name])?;
                    frozen.insert(name, simulated);
                }
            }
        }
        Ok(Self { trainable, frozen })
    }

    pub fn count(&self) -> usize {
        self.trainable.len() + self.frozen.len()
    }

    /// Rebuild only changed matrices, once per optimizer step, never per utterance.
    pub fn view<'a>(&self, master: &'a Weights) -> Result<Cow<'a, Weights>> {
        if self.count() == 0 {
            return Ok(Cow::Borrowed(master));
        }
        let mut view = master.clone();
        view.extend(self.frozen.clone());
        for (name, quantizer) in &self.trainable {
            view.insert(name.clone(), quantizer.simulate(&master[name])?);
        }
        Ok(Cow::Owned(view))
    }
}
