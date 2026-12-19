use crate::errors::{BiasError, ModelPerfResult, ModelPerformanceError};
#[cfg(feature = "python")]
pub(crate) mod py_types_handler {
    use super::{BiasSegmentationCriteria, BiasSegmentationType, SegmentationThresholdType};
    use crate::errors::BiasError;
    use crate::metrics::py_ml_metric::PyMachineLearningMetric;
    use numpy::{
        dtype, PyArray1, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods,
    };
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::pybacked::PyBackedStr;
    use pyo3::types::{PyBool, PyDict, PyDictMethods, PyFloat, PyInt, PyString};
    use std::collections::{HashMap, HashSet};
    use std::env;
    use std::sync::OnceLock;

    pub(crate) type PyI8NpArray1<'a> = Bound<'a, PyArray1<i8>>;
    pub(crate) type PyI32NpArray1<'a> = Bound<'a, PyArray1<i32>>;
    pub(crate) type PyF32NpArray1<'a> = Bound<'a, PyArray1<f32>>;

    type BoolNpArray1<'a> = PyArray1<bool>;

    pub type PyDictResult<'py> = PyResult<Bound<'py, PyDict>>;

    const DEFAULT_DISTRIBUTION_TYPE_HEURISTIC: f32 = 0.05;
    const CARDINALITY_MIN: usize = 3;

    /// Heuristic for the ratio of unique examples to total examples to determine whether a
    /// distribution is continuous or categorical, when the type is ambiguous.
    static DISTRIBUTION_TYPE_HEURISTIC: OnceLock<f32> = OnceLock::new();

    fn get_dist_type_heuristic() -> f32 {
        *(DISTRIBUTION_TYPE_HEURISTIC.get_or_init(|| {
            env::var("FAIR_PERF_DISTRIBUTION_HEURISTIC")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(DEFAULT_DISTRIBUTION_TYPE_HEURISTIC)
        }))
    }

    /// Borrow each [PyBackedStr] as a `&str` without collecting, yielding an [ExactSizeIterator]
    /// for downstream APIs.
    #[inline]
    pub(crate) fn py_str_iter(py_str: &[PyBackedStr]) -> impl ExactSizeIterator<Item = &str> {
        py_str.iter().map(|s| &**s)
    }

    pub(crate) fn map_py_str_enum<'a, T>(keys: &'a [PyBackedStr]) -> Result<Vec<T>, T::Error>
    where
        T: TryFrom<&'a PyBackedStr>,
    {
        let mut result: Vec<T> = Vec::with_capacity(keys.len());
        for key in keys.iter() {
            result.push(T::try_from(key)?);
        }
        Ok(result)
    }

    // Coerce analysis/runtime report into Python Dictionary
    pub(crate) fn report_to_py_dict<'py, T>(
        py: Python<'py>,
        report: HashMap<T, f32>,
    ) -> Bound<'py, PyDict>
    where
        T: PyMachineLearningMetric,
    {
        let dict = PyDict::new(py);
        for (key, val) in report.into_iter() {
            let _ = dict.set_item(key.as_py_str(py), val);
        }
        dict
    }

    /*
     * construct a labeled dataset from explicit segementation criteria
     * passed across from Python.
     *  valid variants (threshold, label, threshold type):
     *   None, Some, None -> read data into string, label application
     *   Some, None, Some -> read data into float, threshold application
     *
     *   other variants are invalid
     * */
    pub(crate) fn label_python_bias_explicit_seg<'py>(
        data: &Bound<'py, PyUntypedArray>,
        seg_threshold: Option<f64>,
        seg_label: Option<String>,
        threshold_type: Option<PyBackedStr>,
    ) -> Result<Vec<i16>, BiasError> {
        match (seg_threshold, seg_label, threshold_type) {
            (Some(thres), None, Some(ttype_str)) => {
                let ttype = SegmentationThresholdType::try_from(&ttype_str)?;
                let seg_crit =
                    BiasSegmentationCriteria::new(thres, BiasSegmentationType::Threshold(ttype));
                // Label directly off of a borrowed view of the numpy buffer, widening to f64.
                determine_type(data.py(), data)
                    .and_then(|passed_type| {
                        map_numeric_f64(data, &passed_type, |v| i16::from(seg_crit.label(&v)))
                    })
                    .map_err(|_| BiasError::BiasConfigError)
            }
            (None, Some(label), None) => {
                apply_label_string(data, &label).map_err(|_| BiasError::BiasConfigError)
            }
            _ => Err(BiasError::BiasConfigError),
        }
    }

    /// The purpose of this type is to be able to use floating point values to create a HashSet.
    /// This is used below when attempting to determine which labeling functionality should be
    /// dispached to based on the number of unique values in the dataset.
    /// Floating point values are typically not supported because they do not implement Eq. This is
    /// simply a wrapper type to manually override the convetional edge case behavior such as
    /// comparison of NaNs. This type uses the same convention as the ordered_float package,
    /// and diverges from the IEEE standard for some NaN properties.
    #[derive(PartialEq)]
    struct OrderedFloat(f64);

    // Acknowledging that this is not canonical.
    #[allow(clippy::non_canonical_partial_ord_impl)]
    impl PartialOrd for OrderedFloat {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for OrderedFloat {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            // Implementation of ordered_float.
            match (self.0.is_nan(), other.0.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                // Guaranteed to be ordered.
                (false, false) => self.0.partial_cmp(&other.0).unwrap(),
            }
        }
    }

    impl Eq for OrderedFloat {}

    impl std::hash::Hash for OrderedFloat {
        fn hash<H: std::hash::Hasher>(&self, hash_state: &mut H) {
            hash_state.write_u64(self.0.to_bits())
        }
    }

    #[derive(PartialEq)]
    pub(crate) enum FpType {
        F32,
        F64,
    }

    #[derive(PartialEq)]
    pub(crate) enum IntType {
        I8,
        I16,
        I32,
        I64,
        U8,
        U16,
        U32,
        U64,
    }

    #[derive(PartialEq)]
    pub(crate) enum PassedType {
        Float(FpType),
        Integer(IntType),
        String,
        Bool,
    }

    /// Utility to extract the type from a PyUntypedArray to work with the dyanmic typed semantics
    /// in Python. Here we attempt to extract the type so we can then generate a Rust data
    /// container that is owned from the data passed by the Python wrapper function.
    ///
    /// Array should have a single type, given numpy backing.
    ///
    /// Returns a `TypeError` for dtypes outside of native-endian bool, integer, and floating point
    /// primitives, numpy unicode strings, and object arrays.
    pub(crate) fn determine_type(
        py: Python<'_>,
        array: &Bound<'_, PyUntypedArray>,
    ) -> PyResult<PassedType> {
        let element_type = array.dtype();

        // Accepted types here are basic primitives, unicode strings, and object arrays.
        let passed_type = if element_type.is_equiv_to(&dtype::<f64>(py)) {
            PassedType::Float(FpType::F64)
        } else if element_type.is_equiv_to(&dtype::<f32>(py)) {
            PassedType::Float(FpType::F32)
        // Signed or unsigned integers.
        } else if element_type.is_equiv_to(&dtype::<i8>(py)) {
            PassedType::Integer(IntType::I8)
        } else if element_type.is_equiv_to(&dtype::<i16>(py)) {
            PassedType::Integer(IntType::I16)
        } else if element_type.is_equiv_to(&dtype::<i32>(py)) {
            PassedType::Integer(IntType::I32)
        } else if element_type.is_equiv_to(&dtype::<i64>(py)) {
            PassedType::Integer(IntType::I64)
        } else if element_type.is_equiv_to(&dtype::<u8>(py)) {
            PassedType::Integer(IntType::U8)
        } else if element_type.is_equiv_to(&dtype::<u16>(py)) {
            PassedType::Integer(IntType::U16)
        } else if element_type.is_equiv_to(&dtype::<u32>(py)) {
            PassedType::Integer(IntType::U32)
        } else if element_type.is_equiv_to(&dtype::<u64>(py)) {
            PassedType::Integer(IntType::U64)
        } else if element_type.is_equiv_to(&dtype::<bool>(py)) {
            PassedType::Bool
        // numpy unicode ('U') and object ('O') arrays are handled as strings.
        } else if matches!(element_type.kind(), b'U' | b'O') {
            PassedType::String
        } else {
            return Err(PyTypeError::new_err(format!(
                "Unsupported array dtype: {element_type}"
            )));
        };
        Ok(passed_type)
    }

    fn get_discrete_bound(n: usize) -> usize {
        let thres = get_dist_type_heuristic();
        ((f64::from(thres) * n as f64) as usize).max(CARDINALITY_MIN)
    }

    /// Map each element of a borrowed 1d numpy array view. Errors if the array is not a 1d array
    /// of `T`.
    #[inline]
    fn map_view<'py, T, R, F>(array: &Bound<'py, PyUntypedArray>, f: F) -> PyResult<Vec<R>>
    where
        T: numpy::Element + Copy,
        F: Fn(T) -> R,
    {
        let typed_array = array.downcast::<PyArray1<T>>()?;
        let readonly = typed_array.readonly();
        Ok(readonly.as_array().iter().map(|v| f(*v)).collect())
    }

    /// Map each element of any numeric (float or integer) array, read as f64, without copying the
    /// underlying buffer. Integers beyond 2^53 lose precision in the widening.
    pub(crate) fn map_numeric_f64<'py, R, F>(
        array: &Bound<'py, PyUntypedArray>,
        passed_type: &PassedType,
        f: F,
    ) -> PyResult<Vec<R>>
    where
        F: Fn(f64) -> R,
    {
        match passed_type {
            PassedType::Float(FpType::F64) => map_view(array, |v: f64| f(v)),
            PassedType::Float(FpType::F32) => map_view(array, |v: f32| f(f64::from(v))),
            PassedType::Integer(IntType::I8) => map_view(array, |v: i8| f(f64::from(v))),
            PassedType::Integer(IntType::I16) => map_view(array, |v: i16| f(f64::from(v))),
            PassedType::Integer(IntType::I32) => map_view(array, |v: i32| f(f64::from(v))),
            PassedType::Integer(IntType::I64) => map_view(array, |v: i64| f(v as f64)),
            PassedType::Integer(IntType::U8) => map_view(array, |v: u8| f(f64::from(v))),
            PassedType::Integer(IntType::U16) => map_view(array, |v: u16| f(f64::from(v))),
            PassedType::Integer(IntType::U32) => map_view(array, |v: u32| f(f64::from(v))),
            PassedType::Integer(IntType::U64) => map_view(array, |v: u64| f(v as f64)),
            PassedType::String | PassedType::Bool => {
                Err(PyTypeError::new_err("Expected an array of numeric type"))
            }
        }
    }

    #[inline]
    fn generate_type_err() -> PyErr {
        PyTypeError::new_err("Data passed in is of hetergeneous types")
    }

    #[inline]
    fn apply_label_string<'py>(
        array: &Bound<'py, PyUntypedArray>,
        label: &str,
    ) -> PyResult<Vec<i16>> {
        let mut labeled_array: Vec<i16> = Vec::with_capacity(array.len());
        for item in array.try_iter()? {
            let is_eq = item?.downcast::<PyString>()?.to_str()? == label;
            labeled_array.push(i16::from(is_eq));
        }
        Ok(labeled_array)
    }

    fn apply_label_fp<'py>(
        array: &Bound<'py, PyUntypedArray>,
        label: f64,
        fp_type: FpType,
    ) -> PyResult<Vec<i16>> {
        let make_ordered = |value: f64| OrderedFloat(value);
        match fp_type {
            FpType::F32 => {
                let widen = |value: f32| f64::from(value);
                apply_label_numeric(array, Some(label), label, widen, make_ordered)
            }
            FpType::F64 => {
                let widen = |value: f64| value;
                apply_label_numeric(array, Some(label), label, widen, make_ordered)
            }
        }
    }

    fn apply_label_int<'py>(
        array: &Bound<'py, PyUntypedArray>,
        eq_label: Option<i64>,
        thres_label: i64,
        int_type: IntType,
    ) -> PyResult<Vec<i16>> {
        let make_ordered = |value: i64| value;
        match int_type {
            IntType::I8 => {
                let widen = |value: i8| i64::from(value);
                apply_label_numeric(array, eq_label, thres_label, widen, make_ordered)
            }
            IntType::I16 => {
                let widen = |value: i16| i64::from(value);
                apply_label_numeric(array, eq_label, thres_label, widen, make_ordered)
            }
            IntType::I32 => {
                let widen = |value: i32| i64::from(value);
                apply_label_numeric(array, eq_label, thres_label, widen, make_ordered)
            }
            IntType::I64 => {
                let widen = |value: i64| value;
                apply_label_numeric(array, eq_label, thres_label, widen, make_ordered)
            }
            IntType::U8 => {
                let widen = |value: u8| i64::from(value);
                apply_label_numeric(array, eq_label, thres_label, widen, make_ordered)
            }
            IntType::U16 => {
                let widen = |value: u16| i64::from(value);
                apply_label_numeric(array, eq_label, thres_label, widen, make_ordered)
            }
            IntType::U32 => {
                let widen = |value: u32| i64::from(value);
                apply_label_numeric(array, eq_label, thres_label, widen, make_ordered)
            }
            IntType::U64 => {
                let widen = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
                apply_label_numeric(array, eq_label, thres_label, widen, make_ordered)
            }
        }
    }

    // `eq_label` is used when the data is determined to be discrete, `None` meaning no value can
    // match. `thres_label` is used when the data is continuous.
    #[inline]
    fn apply_label_numeric<'py, T, L, W, O, V>(
        array: &Bound<'py, PyUntypedArray>,
        eq_label: Option<L>,
        thres_label: L,
        widen: W,
        make_ordered: O,
    ) -> PyResult<Vec<i16>>
    where
        T: numpy::Element + Copy,
        W: Fn(T) -> L,
        O: Fn(L) -> V,
        L: PartialOrd,
        V: std::hash::Hash + Eq,
    {
        let typed_array = array.downcast::<PyArray1<T>>()?;
        let readonly = typed_array.readonly();
        let array_view = readonly.as_array();

        let array_values = || array_view.iter().map(|v| widen(*v));

        let discrete_bound = get_discrete_bound(array_view.len());

        let mut cardinality_set: HashSet<V> = HashSet::new();
        let mut is_discrete = true;
        for v in array_values().map(make_ordered) {
            cardinality_set.insert(v);
            if cardinality_set.len() > discrete_bound {
                is_discrete = false;
                break;
            }
        }

        let dist = match (is_discrete, eq_label) {
            (true, Some(eq_label)) => array_values()
                .map(|value| i16::from(value == eq_label))
                .collect(),
            (true, None) => vec![0_i16; array_view.len()],
            (false, _) => array_values()
                .map(|value| i16::from(value >= thres_label))
                .collect(),
        };

        Ok(dist)
    }

    // Handles untyped nature of python data. Determines type and labels accordingly. This function
    // will error if the underlying type identification is incorrect.
    pub(crate) fn apply_label<'py>(
        py: Python<'py>,
        array: &Bound<'py, PyUntypedArray>,
        label: Bound<'py, PyAny>,
    ) -> PyResult<Vec<i16>> {
        let pred_type = determine_type(py, array)?;

        // Generate a labeled array based on the observed type.
        let labeled_array: Vec<i16> = match pred_type {
            PassedType::Bool => {
                let typed_array = array.downcast::<BoolNpArray1>()?;
                let readonly = typed_array.readonly();
                let array_view = readonly.as_array();

                let label = if label.is_instance_of::<PyBool>() {
                    label.extract::<bool>()?
                } else if label.is_instance_of::<PyInt>() {
                    // Truthy is integer not 0.
                    label.extract::<i64>()? >= 1
                } else {
                    return Err(generate_type_err());
                };
                array_view
                    .into_iter()
                    .map(|value| i16::from(*value == label))
                    .collect()
            }
            PassedType::String => {
                if !label.is_instance_of::<PyString>() {
                    return Err(generate_type_err());
                }

                let data_label: String = label.extract::<String>()?;
                apply_label_string(array, &data_label)?
            }
            PassedType::Float(fp_type) => {
                // handling users passing float vs int as label_or_threshold
                let data_label: f64 = if label.is_instance_of::<PyFloat>() {
                    label.extract::<f64>()?
                } else if label.is_instance_of::<PyInt>() {
                    label.extract::<i64>()? as f64
                } else {
                    return Err(generate_type_err());
                };

                apply_label_fp(array, data_label, fp_type)?
            }
            PassedType::Integer(int_type) => {
                // handling users passing float vs int as label_or_threshold
                let (eq_label, thres_label): (Option<i64>, i64) =
                    if label.is_instance_of::<PyFloat>() {
                        let float_label = label.extract::<f64>()?;
                        if !float_label.is_finite() {
                            return Err(PyValueError::new_err(
                                "label_or_threshold must be finite for integer data",
                            ));
                        }
                        // For integers, v >= t is equivalent to v >= ceil(t). A label with a
                        // fractional part can never equal an integer value.
                        let eq_label = (float_label.fract() == 0_f64).then_some(float_label as i64);
                        (eq_label, float_label.ceil() as i64)
                    } else if label.is_instance_of::<PyInt>() {
                        let int_label = label.extract::<i64>()?;
                        (Some(int_label), int_label)
                    } else {
                        return Err(generate_type_err());
                    };

                apply_label_int(array, eq_label, thres_label, int_type)?
            }
        };
        Ok(labeled_array)
    }
}

#[inline]
pub(crate) fn bool_to_f32(v: bool) -> f32 {
    v as usize as f32
}

pub(crate) trait ApplyThreshold {
    fn apply_threshold(&self, threshold: &Self) -> Self;
}

impl ApplyThreshold for f32 {
    fn apply_threshold(&self, threshold: &f32) -> f32 {
        bool_to_f32(self.ge(threshold))
    }
}

pub(crate) struct ConfusionPushPayload {
    pub(crate) true_gt: bool,
    pub(crate) true_pred: bool,
}

pub(crate) struct ConditionalConfusionPushPayload {
    pub(crate) true_gt: bool,
    pub(crate) true_pred: bool,
    pub(crate) cond: bool,
}
// Type to hold confusion matrix for binary type classification. This allows for much cheaper
// computation of many of the classic classification metrics
#[derive(Default, Debug, PartialEq)]
pub(crate) struct ConfusionMatrix {
    pub(crate) true_p: f32,
    pub(crate) false_p: f32,
    pub(crate) true_n: f32,
    pub(crate) false_n: f32,
}

impl ConfusionMatrix {
    #[inline]
    pub(crate) fn push_tp_samples(&mut self, t: i16, p: i16) {
        self.true_p += (t == 1 && p == 1) as usize as f32;
        self.true_n += (t == 0 && p == 0) as usize as f32;
        self.false_p += (t == 0 && p == 1) as usize as f32;
        self.false_n += (t == 1 && p == 0) as usize as f32;
    }

    pub(crate) fn clear(&mut self) {
        self.true_p = 0_f32;
        self.false_p = 0_f32;
        self.false_n = 0_f32;
        self.true_n = 0_f32;
    }

    pub(crate) fn len(&self) -> f32 {
        self.true_p + self.false_p + self.false_n + self.true_n
    }

    /// The ratio of TN to FP. Describes how much the model biases toward a false negative
    /// prediction versus a false positive prediction.
    pub(crate) fn fn_fp_ratio(&self) -> ModelPerfResult<f32> {
        if self.false_p == 0_f32 {
            return Err(ModelPerformanceError::InvalidData);
        }

        Ok(self.false_n / self.false_p)
    }

    /// The rate of accurate rejection. TN / TN + FN
    pub(crate) fn rejection_rate_acc(&self) -> ModelPerfResult<f32> {
        let n_negative = self.true_n + self.false_n;
        if n_negative == 0_f32 {
            return Err(ModelPerformanceError::InvalidData);
        }
        Ok(self.true_n / n_negative)
    }

    /// Deriving the classifcation accuracy from TP + TN / TP + TN + FP + FN
    #[inline]
    pub(crate) fn accuracy(&self) -> f32 {
        (self.true_p + self.true_n) / self.len()
    }

    /// Push a single record update to the confusion matrix.
    #[inline]
    pub(crate) fn push(&mut self, payload: ConfusionPushPayload) {
        let ConfusionPushPayload { true_gt, true_pred } = payload;
        self.true_p += bool_to_f32(true_gt && true_pred);
        self.false_p += bool_to_f32(!true_gt && true_pred);
        self.true_n += bool_to_f32(!true_gt && !true_pred);
        self.false_n += bool_to_f32(true_gt && !true_pred);
    }

    /// Method to conditionally update the confusion matrix state. The intention here to allow
    /// upstream code to avoid branching based on which demographic class belongs to. Allows for
    /// inline branchless computations to be maintained, and all update logic stays in the same
    /// place.
    #[inline]
    pub(crate) fn conditional_push(&mut self, payload: ConditionalConfusionPushPayload) {
        let ConditionalConfusionPushPayload {
            cond,
            true_gt,
            true_pred,
        } = payload;
        self.true_p += bool_to_f32(cond && (true_gt && true_pred));
        self.false_p += bool_to_f32(cond && (!true_gt && true_pred));
        self.true_n += bool_to_f32(cond && (!true_gt && !true_pred));
        self.false_n += bool_to_f32(cond && (true_gt && !true_pred));
    }

    /// Pushes a batch dataset of inference and ground truth examples into the confusion matrix.
    /// The true/false label is applied by the closure passed to compute the result. This allows
    /// for dynamic labeling, and this method can be used accross binary classification and
    /// logistic regression contexts.
    pub(crate) fn push_dataset<T, F: Fn(&T) -> bool>(
        &mut self,
        y_true: &[T],
        y_pred: &[T],
        label_f: F,
    ) -> ModelPerfResult<()> {
        if y_true.len() != y_pred.len() {
            return Err(ModelPerformanceError::DataVectorLengthMismatch);
        }
        for (y_true, y_pred) in crate::zip_iters!(y_true, y_pred) {
            self.push(ConfusionPushPayload {
                true_gt: label_f(y_true),
                true_pred: label_f(y_pred),
            });
        }
        Ok(())
    }
}
/// Defines segmentation definition for [`BiasSegmentationType::Threshold`].
#[derive(PartialEq, Clone, Debug)]
pub enum SegmentationThresholdType {
    GreaterThan,
    GreaterThanEqualTo,
    LessThan,
    LessThanEqualTo,
}

impl TryFrom<&str> for SegmentationThresholdType {
    type Error = BiasError;
    fn try_from(val: &str) -> Result<Self, Self::Error> {
        match val {
            "GreaterThan" => Ok(Self::GreaterThan),
            "GreaterThanEqualTo" => Ok(Self::GreaterThanEqualTo),
            "LessThan" => Ok(Self::LessThan),
            "LessThanEqualTo" => Ok(Self::LessThanEqualTo),
            _ => Err(Self::Error::BiasConfigError),
        }
    }
}

#[cfg(feature = "python")]
impl TryFrom<&pyo3::pybacked::PyBackedStr> for SegmentationThresholdType {
    type Error = BiasError;
    fn try_from(py_val: &pyo3::pybacked::PyBackedStr) -> Result<Self, Self::Error> {
        Self::try_from(&**py_val)
    }
}

/// Enum to differentiate between an array that is going to be segmented by label versus by a
/// threshold. Dicrete data should be segmented by a label and continuous data should be segmented
/// by a threshold. For example a categorical dataset should use the label variant, where as a
/// linear regression prediction dataset should use the threshold.
#[derive(PartialEq, Clone, Debug)]
pub enum BiasSegmentationType {
    Label,
    Threshold(SegmentationThresholdType),
}

/// Type to identify how bias data will be segmented into positive and negative classes. This can
/// be applied to feature classes, prediction classes, and ground truth classes. All bias analysis
/// in this crate is based on segmentation of all data into a positive and negative class. The
/// feature data is segmented into "advantaged" and "disadvantaged" groups, where predictions and
/// ground truth examples are segmented into "positive" and "negative" outcomes.
///
/// Continuous data is segmented into positive and negative classes based on some threshold, and
/// discrete data is segmented based on some label, this labeling can either dictate the advantaged
/// or disadvantaged group. To gain analysis on multiple classes, the same data can be segmented in
/// multiple ways for different dimensions of analysis/montioring. Given the labeling involved, the
/// type that performs the segmentation must implement 'PartialOrd' and 'PartialEq'. The
/// segmentation operation is dictated by the 'BiasSegmentationType' passed on construction.
///
/// This intentionally does not implement Clone, to avoid narrowing the scope of possible types that
/// can be used.
/// This type is cheap enough to reconstruct when needed
#[derive(Debug)]
pub struct BiasSegmentationCriteria<T>
where
    T: PartialOrd,
{
    seg_value: T,
    stype: BiasSegmentationType,
}

impl<T> BiasSegmentationCriteria<T>
where
    T: PartialOrd + PartialEq,
{
    pub fn new(seg_value: T, stype: BiasSegmentationType) -> BiasSegmentationCriteria<T> {
        BiasSegmentationCriteria { seg_value, stype }
    }

    /// Compute the class segmentation of the value passed. true refers to the abritrary label associated
    /// with the favored class and false refers to the disfavored class.
    #[inline]
    pub(crate) fn label(&self, eval_value: &T) -> bool {
        use BiasSegmentationType as BST;
        use SegmentationThresholdType as STT;
        match &self.stype {
            BST::Label => self.seg_value.eq(eval_value),
            BST::Threshold(ref ttype) => match *ttype {
                STT::LessThan => eval_value.lt(&self.seg_value),
                STT::LessThanEqualTo => eval_value.le(&self.seg_value),
                STT::GreaterThan => eval_value.gt(&self.seg_value),
                STT::GreaterThanEqualTo => eval_value.ge(&self.seg_value),
            },
        }
    }

    #[inline]
    fn generate_labeled_array(&self, array: &[T]) -> Vec<i16> {
        array.iter().map(|v| self.label(v).into()).collect()
    }
}

/// Type to organize bias monitor inputs and differentiate between a continuous and a discrete
/// feature. This can be defined once if bias is performed across multiple features, the baseline
/// data just needs to live as long as all analysis computations. This is also cheap to clone, for
/// easy resuse.
pub struct BiasDataPayload<'a, T>
where
    T: PartialOrd,
{
    pub(crate) data: &'a [T],
    pub(crate) segmentation_criteria: BiasSegmentationCriteria<T>,
}

impl<'a, T> BiasDataPayload<'a, T>
where
    T: PartialOrd,
{
    /// Constructor for BiasDataPayload. The type in the slice must be the same as the type passed
    /// for the segmentation criteria.
    pub fn new_from_parts(
        data: &'a [T],
        seg_value: T,
        stype: BiasSegmentationType,
    ) -> BiasDataPayload<'a, T> {
        let segmentation_criteria = BiasSegmentationCriteria { seg_value, stype };

        BiasDataPayload {
            data,
            segmentation_criteria,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }

    /// Constructor from already formed 'BiasSegmentationCriteria'.
    pub fn new_from_criteria(
        data: &'a [T],
        segmentation_criteria: BiasSegmentationCriteria<T>,
    ) -> BiasDataPayload<'a, T> {
        BiasDataPayload {
            data,
            segmentation_criteria,
        }
    }

    pub(crate) fn generate_labeled_data(&self) -> Vec<i16> {
        self.segmentation_criteria.generate_labeled_array(self.data)
    }
}

#[cfg(test)]
mod data_handler_tests {
    use super::*;

    #[test]
    fn test_label_bias_seg() {
        // test that the correct label is assigned when the segmentation criteria is label
        let seg = BiasSegmentationCriteria::new(1_i32, BiasSegmentationType::Label);
        assert_eq!(seg.label(&0), false);
        assert_eq!(seg.label(&1), true);
    }

    #[test]
    fn test_threshold_bias_seg() {
        // test that the correct label is assigned when the segmentation criteria is label
        let seg = BiasSegmentationCriteria::new(
            0.5_f32,
            BiasSegmentationType::Threshold(SegmentationThresholdType::GreaterThanEqualTo),
        );
        assert_eq!(seg.label(&0.1_f32), false);
        assert_eq!(seg.label(&0.5_f32), true);
        assert_eq!(seg.label(&0.6_f32), true);
    }

    #[test]
    fn test_confusion_push() {
        let mut c_matrix = ConfusionMatrix::default();

        c_matrix.push(ConfusionPushPayload {
            true_gt: false,
            true_pred: false,
        });
        c_matrix.push(ConfusionPushPayload {
            true_gt: true,
            true_pred: true,
        });
        c_matrix.push(ConfusionPushPayload {
            true_gt: false,
            true_pred: true,
        });
        c_matrix.push(ConfusionPushPayload {
            true_gt: true,
            true_pred: false,
        });
        dbg!(&c_matrix);
        assert!(
            c_matrix.true_n == 1_f32
                && c_matrix.true_p == 1_f32
                && c_matrix.false_n == 1_f32
                && c_matrix.false_p == 1_f32
        );

        c_matrix.push(ConfusionPushPayload {
            true_gt: true,
            true_pred: false,
        });
        assert!(
            c_matrix.true_n == 1_f32
                && c_matrix.true_p == 1_f32
                && c_matrix.false_n == 2_f32
                && c_matrix.false_p == 1_f32
        );

        c_matrix.push(ConfusionPushPayload {
            true_gt: true,
            true_pred: true,
        });
        assert!(
            c_matrix.true_n == 1_f32
                && c_matrix.true_p == 2_f32
                && c_matrix.false_n == 2_f32
                && c_matrix.false_p == 1_f32
        );
        c_matrix.push(ConfusionPushPayload {
            true_gt: false,
            true_pred: true,
        });
        assert!(
            c_matrix.true_n == 1_f32
                && c_matrix.true_p == 2_f32
                && c_matrix.false_n == 2_f32
                && c_matrix.false_p == 2_f32
        );
        c_matrix.push(ConfusionPushPayload {
            true_gt: false,
            true_pred: false,
        });
        assert!(
            c_matrix.true_n == 2_f32
                && c_matrix.true_p == 2_f32
                && c_matrix.false_n == 2_f32
                && c_matrix.false_p == 2_f32
        );
    }

    #[test]
    fn bias_segmentation_label() {
        let seg = BiasSegmentationCriteria::new(1, BiasSegmentationType::Label);

        assert!(seg.label(&1));
        assert!(!seg.label(&0));
    }

    #[test]
    fn bias_segmentation_gt() {
        let seg = BiasSegmentationCriteria::new(
            0.5_f32,
            BiasSegmentationType::Threshold(SegmentationThresholdType::GreaterThan),
        );

        assert!(seg.label(&1_f32));
        assert!(!seg.label(&0_f32));
    }

    #[test]
    fn bias_segmentation_ge() {
        let seg = BiasSegmentationCriteria::new(
            0.5_f32,
            BiasSegmentationType::Threshold(SegmentationThresholdType::GreaterThanEqualTo),
        );

        assert!(seg.label(&0.5_f32));
        assert!(!seg.label(&0_f32));
    }

    #[test]
    fn bias_segmentation_lt() {
        let seg = BiasSegmentationCriteria::new(
            0.5_f32,
            BiasSegmentationType::Threshold(SegmentationThresholdType::LessThan),
        );

        assert!(!seg.label(&1_f32));
        assert!(seg.label(&0_f32));
    }
    #[test]
    fn bias_segmentation_le() {
        let seg = BiasSegmentationCriteria::new(
            0.5_f32,
            BiasSegmentationType::Threshold(SegmentationThresholdType::LessThanEqualTo),
        );

        assert!(seg.label(&0.5_f32));
        assert!(!seg.label(&1_f32));
    }
}
