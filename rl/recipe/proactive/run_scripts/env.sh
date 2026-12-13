# Load local settings for RL training into the current shell. train_grpo.sh
# sources it; it can also be sourced by hand:
#   source rl/recipe/proactive/run_scripts/env.sh
#
# Sources <repo>/.env (exported) and then run_scripts/env.local.sh if they
# exist; see env.local.example.sh for the variables train_grpo.sh expects.
# Variables that are already set (e.g. `SFT_CKPT=... bash train_grpo.sh`) take
# precedence: a NAME=... / export NAME=... line in these files does not
# override them. Assignments that reference their own old value (e.g.
# PATH=/x:$PATH) still apply. The original values are restored only after both
# files are sourced, so variables the files derive from them (e.g.
# PROACT_TRAIN_FILE="$PROACT_RL_DATA_DIR/train.jsonl") use the files' values;
# set the derived variables directly to override them.

_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PROJECT_ROOT="$(cd "$_HERE/../../../.." && pwd)"

_env_files=()
for _env_file in "$_PROJECT_ROOT/.env" "$_HERE/env.local.sh"; do
    [ -f "$_env_file" ] && _env_files+=("$_env_file")
done

# Remember the values of already-set variables that the files assign.
_env_names=()
_env_values=()
if (( ${#_env_files[@]} > 0 )); then
    for _env_name in $(sed -nE 's/^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=.*/\2/p' \
            "${_env_files[@]}" | sort -u); do
        [ -n "${!_env_name+x}" ] || continue
        grep -Eq "^[[:space:]]*(export[[:space:]]+)?${_env_name}=.*\\\$\\{?${_env_name}([^A-Za-z0-9_]|\$)" \
            "${_env_files[@]}" && continue
        _env_names+=("$_env_name")
        _env_values+=("${!_env_name}")
    done
fi

if [ -f "$_PROJECT_ROOT/.env" ]; then
    set -a
    source "$_PROJECT_ROOT/.env"
    set +a
fi

if [ -f "$_HERE/env.local.sh" ]; then
    source "$_HERE/env.local.sh"
fi

for _env_i in "${!_env_names[@]}"; do
    printf -v "${_env_names[_env_i]}" '%s' "${_env_values[_env_i]}"
done

unset _HERE _PROJECT_ROOT _env_files _env_file _env_names _env_values _env_name _env_i
