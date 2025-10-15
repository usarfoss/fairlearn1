# Adversarial Debiasing Refactoring Notes

This document summarizes the refactoring changes made to the Adversarial Debiasing implementation to address issue #4.

## Changes Made

### 1. Moved Type Inference to Base Class
- Removed dependency on `_preprocessor.py`
- Integrated `type_of_target` inference directly into `_AdversarialFairness` base class
- Created `_create_transformer()` method for reactive transformer creation

### 2. Made Preprocessing Reactive to Data
- Split `__setup()` method into three phases:
  - `_validate_parameters()`: Validate all parameters
  - `_setup_data_processing()`: Process data reactively based on actual input
  - `_setup_backend_engine()`: Create neural networks after data processing
- Data type inference now happens after seeing actual data, not predictively

### 3. Neural Networks Created After Preprocessing
- Backend engine initialization moved to after data preprocessing
- Neural network dimensions determined from processed data shapes
- Eliminates need to predict shapes of one-hot-encoded matrices

### 4. Removed _preprocessor.py
- Eliminated separate preprocessor module as requested
- Functionality integrated into base class with `_FloatTransformer` and `_PassThroughTransformer`
- Forces users to specify loss functions through base class in edge cases

## Benefits

1. **Reactive Processing**: No longer need to predict data shapes - react to actual data
2. **Simplified Architecture**: Eliminated separate preprocessor module
3. **Better Flexibility**: Can handle arbitrary data types and shapes more easily
4. **Cleaner Code**: Centralized type inference and preprocessing logic
5. **Future Extensibility**: Easier to expose AdversarialFairness base class for custom loss functions

## Backward Compatibility

- Public API remains unchanged
- All existing functionality preserved
- Tests updated to use new internal classes
- No breaking changes for end users

## Implementation Details

- `_FloatTransformer`: Handles data transformation with optional sklearn transformers
- `_PassThroughTransformer`: Minimal processing for continuous data
- Reactive data processing ensures optimal handling of different data types
- Neural network creation deferred until after data preprocessing is complete