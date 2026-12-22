use std::{collections::HashMap, hash::Hash};

use serde::Serialize;

use crate::drift::baseline::IdxMap;

/// Export of a continuous baseline distribution. The bin edges are included so the histogram
/// can be interpreted on its own.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ContinuousBaselineExport {
    /// The histogram bin edges derived from the baseline dataset.
    pub bin_edges: Vec<f64>,
    /// Proportion of baseline samples in each bin, including both tail bins. Sums to 1.0.
    pub bins: Vec<f64>,
}

/// Export of a categorical baseline distribution. Labels not observed in the baseline have no
/// baseline share by construction, so there is no unseen bucket here.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CategoricalBaselineExport<T: Hash + Eq> {
    /// Proportion of baseline samples with each label. Sums to 1.0.
    pub bins: HashMap<T, f64>,
}

/// Read only view of a continuous baseline distribution, borrowing the underlying buffers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ContinuousBaselineView<'a> {
    /// The histogram bin edges derived from the baseline dataset.
    pub bin_edges: &'a [f64],
    /// Proportion of baseline samples in each bin, including both tail bins. Sums to 1.0.
    pub bins: &'a [f64],
}

impl<'a> ContinuousBaselineView<'a> {
    pub fn to_export(self) -> ContinuousBaselineExport {
        let Self { bin_edges, bins } = self;
        let bin_edges = bin_edges.to_owned();
        let bins = bins.to_owned();

        ContinuousBaselineExport { bin_edges, bins }
    }
}

/// Read only view of a categorical baseline distribution, borrowing the underlying label index
/// and bins.
#[derive(Debug)]
pub struct CategoricalBaselineView<'a, T: Hash + Eq> {
    /// Label to bin index map of the baseline.
    pub(crate) idx_map: &'a IdxMap<T>,
    /// Proportion of baseline samples in each bin.
    pub(crate) bins: &'a [f64],
}

impl<'a, T: Hash + Eq> Clone for CategoricalBaselineView<'a, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: Hash + Eq> Copy for CategoricalBaselineView<'a, T> {}

impl<'a, T: Hash + Eq + Clone> CategoricalBaselineView<'a, T> {
    pub fn to_export(self) -> CategoricalBaselineExport<T> {
        let mut bins = HashMap::with_capacity(self.idx_map.len());
        for (label, idx) in self.idx_map.iter() {
            bins.insert(label.clone(), self.bins[*idx]);
        }
        CategoricalBaselineExport { bins }
    }
}
