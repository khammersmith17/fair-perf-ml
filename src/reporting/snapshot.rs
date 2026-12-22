use std::{collections::HashMap, hash::Hash};

use serde::Serialize;

use crate::drift::baseline::IdxMap;

/// Point-in-time snapshot of a categorical runtime stream against its baseline.
///
/// All bin values are proportions of `total_samples`, so raw counts can be recovered by
/// multiplying through.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CategoricalRuntimeSnapshot<T: Hash + Eq> {
    /// Proportion of stream samples with each baseline label.
    pub bins: HashMap<T, f64>,
    /// Proportion of stream samples with labels not observed in the baseline.
    pub unseen: f64,
    /// Number of samples in the stream window. In decay mode this is the effective (decayed)
    /// sample count.
    pub total_samples: f64,
}

/// Read only view of a categorical runtime stream, borrowing the underlying label index and
/// stream bins. The stream bins hold raw counts, the final bin being labels not observed in the
/// baseline.
#[derive(Debug)]
pub struct CategoricalRuntimeSnapshotView<'a, T: Hash + Eq> {
    /// Label to bin index map of the baseline.
    pub(crate) idx_map: &'a IdxMap<T>,
    /// Raw stream counts per bin.
    pub(crate) stream_bins: &'a [f64],
    /// Number of samples in the stream window. In decay mode this is the effective (decayed)
    /// sample count.
    pub(crate) total_samples: f64,
}

impl<'a, T: Hash + Eq> Clone for CategoricalRuntimeSnapshotView<'a, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: Hash + Eq> Copy for CategoricalRuntimeSnapshotView<'a, T> {}

impl<'a, T: Hash + Eq + Clone> CategoricalRuntimeSnapshotView<'a, T> {
    /// Copy into an owned snapshot, normalizing the raw stream counts by `total_samples`.
    pub fn to_export(self) -> CategoricalRuntimeSnapshot<T> {
        let mut bins = HashMap::with_capacity(self.idx_map.len());
        for (label, idx) in self.idx_map.iter() {
            bins.insert(label.clone(), self.stream_bins[*idx] / self.total_samples);
        }
        // the final bin is reserved for labels not observed in the baseline
        let unseen = self.stream_bins.last().copied().unwrap_or(0_f64) / self.total_samples;

        CategoricalRuntimeSnapshot {
            bins,
            unseen,
            total_samples: self.total_samples,
        }
    }
}

/// Point-in-time snapshot of a continuous runtime stream against its baseline.
///
/// All bin values are proportions, so raw counts can be recovered by multiplying through by
/// `total_samples`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ContinuousRuntimeSnapshot {
    /// The histogram bin edges derived from the baseline dataset.
    pub bin_edges: Vec<f64>,
    /// Proportion of baseline samples in each bin, including both tail bins.
    pub baseline_bins: Vec<f64>,
    /// Proportion of stream samples in each bin, including both tail bins.
    pub stream_bins: Vec<f64>,
    /// Number of samples in the stream window. In decay mode this is the effective (decayed)
    /// sample count.
    pub total_samples: f64,
}

/// Read only view of a continuous runtime stream against its baseline, borrowing the underlying
/// buffers. The stream bins hold raw counts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ContinuousRuntimeSnapshotView<'a> {
    /// The histogram bin edges derived from the baseline dataset.
    pub bin_edges: &'a [f64],
    /// Proportion of baseline samples in each bin, including both tail bins.
    pub baseline_bins: &'a [f64],
    /// Raw stream counts per bin, including both tail bins.
    pub stream_bins: &'a [f64],
    /// Number of samples in the stream window. In decay mode this is the effective (decayed)
    /// sample count.
    pub total_samples: f64,
}

impl<'a> ContinuousRuntimeSnapshotView<'a> {
    /// Copy into an owned snapshot, normalizing the raw stream counts by `total_samples`.
    pub fn to_export(self) -> ContinuousRuntimeSnapshot {
        let Self {
            bin_edges,
            baseline_bins,
            stream_bins,
            total_samples,
        } = self;
        let stream_bins = stream_bins
            .iter()
            .map(|count| *count / total_samples)
            .collect();

        ContinuousRuntimeSnapshot {
            bin_edges: bin_edges.to_owned(),
            baseline_bins: baseline_bins.to_owned(),
            stream_bins,
            total_samples,
        }
    }
}
