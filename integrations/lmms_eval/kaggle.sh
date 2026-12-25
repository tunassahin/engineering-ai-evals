#!/bin/bash
# SketchBench through lmms-eval in a Kaggle Benchmarks notebook. One cell:
#   !curl -sL https://raw.githubusercontent.com/tunassahin/engineering-ai-evals/main/integrations/lmms_eval/kaggle.sh | bash
# MODEL and LIMIT (items per task) can be set before it.
set -eo pipefail
MODEL=${MODEL:-google/gemini-3.5-flash-lite}
LIMIT=${LIMIT:-40}
W=${W:-/tmp/lmms}
OUT=${OUT:-/kaggle/working/lmms}
mkdir -p "$W" "$OUT"

# Kaggle keeps the address and the key of its models in the environment, or in a file its library loads.
eval "$(python3 - <<'P'
import contextlib, io, os, shlex
if "MODEL_PROXY_URL" not in os.environ:
    with contextlib.suppress(Exception), contextlib.redirect_stdout(io.StringIO()):
        import kaggle_benchmarks  # noqa: F401
url, key = os.environ.get("MODEL_PROXY_URL", ""), os.environ.get("MODEL_PROXY_API_KEY", "")
for end in ("/openapi", "/genai"):
    url = url.removesuffix(end)
print(f"export OPENAI_API_BASE={shlex.quote(url + '/openapi' if url else '')} OPENAI_API_KEY={shlex.quote(key)}")
P
)"
if [ -z "$OPENAI_API_BASE" ] || [ -z "$OPENAI_API_KEY" ]; then
  echo "This notebook has no access to Kaggle's models. Open it from kaggle.com/benchmarks."; exit 1
fi

echo "1/3 installing (a few minutes)"
command -v uv >/dev/null || python3 -m pip install -q uv
[ -d "$W/lmms-eval" ] || git clone -q --depth 1 https://github.com/EvolvingLMMs-Lab/lmms-eval "$W/lmms-eval"
[ -d "$W/evals" ] || git clone -q --depth 1 https://github.com/tunassahin/engineering-ai-evals "$W/evals"
rm -rf "$W/lmms-eval/lmms_eval/tasks/sketchbench"
cp -r "$W/evals/integrations/lmms_eval/sketchbench" "$W/lmms-eval/lmms_eval/tasks/"
export VIRTUAL_ENV="$W/venv"
[ -d "$VIRTUAL_ENV" ] || uv venv -q -p 3.12 "$VIRTUAL_ENV"
# the models run on Kaggle's side, so the small build of torch without a graphics card is enough
uv pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu || echo "   small torch not available, taking the normal one"
uv pip install -q -e "$W/lmms-eval"

echo "2/3 asking $MODEL, $LIMIT items per task"
cd "$W/lmms-eval"
ARGS="model_version=$MODEL,timeout=600,num_concurrent=4"
CMD="python -m lmms_eval --model openai --model_args $ARGS --tasks sketchbench --batch_size 1 --limit $LIMIT --log_samples --output_path $OUT"
{ echo "lmms-eval $(git rev-parse --short HEAD), engineering-ai-evals $(git -C "$W/evals" rev-parse --short HEAD)"; echo "$CMD"; } > "$OUT/run.txt"
PATH="$VIRTUAL_ENV/bin:$PATH" $CMD >> "$OUT/run.txt" 2>&1 || { tail -30 "$OUT/run.txt"; exit 1; }

echo "3/3 done"
grep -E "^\|" "$OUT/run.txt" | head -20
python3 - "$OUT" <<'P'
import shutil, sys
print("Send this file:", shutil.make_archive(sys.argv[1], "zip", sys.argv[1]))
P
