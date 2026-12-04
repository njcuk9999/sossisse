# SOSSISSE Agent Guidelines

## Python style

- Follow the surrounding SOSSISSE/APERO style and the guidance in
  `apero-drs/AGENTS.md` where it applies.
- Preserve clear section separators and concise comments around non-obvious
  scientific or control-flow steps.
- New or modified functions should type all parameters and return values and
  document every parameter and the return value in the docstring.
- Prefer `np.array(...)` to `np.asarray(...)`; copies prevent accidental
  mutation of caller-owned scientific arrays.
- Import APERO math as `from aperocore import math as mp` and use `mp.*`
  wrappers in place of NumPy reductions when an equivalent exists. Keep raw
  NumPy operations for functions without an APERO wrapper.
- Break complex expressions into descriptive intermediates. Readers should be
  able to inspect each min/max, mask, weight, and propagated value separately.
  Do not nest multiple min/max or array expressions on one line.
- Never use trailing backslash (`\`) line continuations. Restructure the
  expression or use parentheses, lists, or dictionaries.
- For calls or definitions that do not fit one line, align continued
  arguments beneath the opening parenthesis:

  ```python
  value = function(first_argument, second_argument,
                   third_argument, fourth_argument)
  ```

  Do not align continuation arguments at only one extra indentation level.
- Assign a multi-line calculation result before assigning it into an output
  array, for example `error_value = ...` followed by
  `err_bin[index] = error_value`.
- For long delegated calls, use contextual `*_args` and `*_kwargs` names,
  then unpack returned values on a separate line. Avoid generic `args` and
  `kwargs` except for actual function inputs.

## Validation

- Run the narrow tests that cover the changed scientific behavior.
- Compile touched Python modules and run `git diff --check` before finishing.
