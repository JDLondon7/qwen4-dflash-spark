# vLLM nightly f8d35134 (the build every number in results/ was measured on), plus one patch
# that lets Qwen4 serve the DFlash2 drafter. Nothing else is added or upgraded.
# Build: docker build -t qwen4-dflash-spark:vllm-f8d35134 .   (serve.sh does this for you)
FROM vllm/vllm-openai@sha256:962500dbd74500dcedbb3fa25ade51912e33fe06794fb2dc58b2432acf5ae344
COPY patches /opt/qwen4-dflash-spark/patches
RUN VLLM_DIR=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))") \
 && for p in /opt/qwen4-dflash-spark/patches/*.patch; do \
      echo "applying $p"; patch -d "$VLLM_DIR" -p1 --forward --batch < "$p" || exit 1; \
    done \
 && find "$VLLM_DIR" -name '*.orig' -delete \
 && grep -q 'aux_hidden_states.append(block_input)' "$VLLM_DIR/models/qwen4_exp/nvidia/model.py"
