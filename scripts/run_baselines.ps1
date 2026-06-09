$methods = @(
    "finetune",
    "joint_training",
    "experience_replay",
    "derpp",
    "ewc",
    "lwf"
)
$heads = @("fixed", "dynamic")
$seeds = @(42, 43, 44)
$python = if ($env:AMR_CIL_PYTHON) { $env:AMR_CIL_PYTHON } else { "python" }

foreach ($method in $methods) {
    foreach ($head in $heads) {
        foreach ($seed in $seeds) {
            & $python scripts/train.py "method=$method" "head=$head" "seed=$seed"
            if ($LASTEXITCODE -ne 0) {
                throw "Experiment failed: method=$method head=$head seed=$seed"
            }
        }
    }
}
