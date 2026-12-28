#!/usr/bin/env bash
# Run from the project root. Never starts a training job or opens the test split.
set -euo pipefail
r=results/r18_development_20261217
py=env/dpgs/bin/python
active() {
    local name
    for name in matrix0 matrix1 post; do
        if systemctl --user is-active --quiet "threeview-r18-$name-20261217.service"; then
            return 0
        fi
    done
    return 1
}
while active; do
    (
        flock -x 9
        "$py" -B scripts/r18/post_audit.py --run "$r" --summary-only
        "$py" -B scripts/r18/completion.py --run "$r"
    ) 9>>"$r/publish.lock"
    sleep 90
done
(
    flock -x 9
    "$py" -B scripts/r18/report.py --run "$r"
    "$py" -B scripts/r18/post_audit.py --run "$r" --summary-only
    "$py" -B scripts/r18/completion.py --run "$r" --final
) 9>>"$r/publish.lock"
