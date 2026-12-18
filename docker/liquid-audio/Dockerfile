# Build context: docker/liquid-audio (never sends models or local source edits).
ARG BUILD_BASE=nvidia/cuda:12.6.3-devel-ubuntu22.04@sha256:d49bb8a4ff97fb5fe477947a3f02aa8c0a53eae77e11f00ec28618a0bcaa2ad1
ARG RUN_BASE=nvidia/cuda:12.6.3-runtime-ubuntu22.04@sha256:63a18dd805367dacfb077aeced8384ab2fb569598ec5f5f5220c3f90a5c23650
FROM ${BUILD_BASE} AS build
ARG SOURCE_URL=https://github.com/tdakhran/llama.cpp.git
ARG SOURCE_REV=ec9d1fdd9cc18643c5e161b65b8053f6f6f34a4b
ARG CUDA_ARCHITECTURES=89
ARG BUILD_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates libssl-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git init . && git remote add origin "${SOURCE_URL}" \
    && git fetch --depth 1 origin "${SOURCE_REV}" \
    && git checkout --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${SOURCE_REV}"
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DGGML_NATIVE=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build --target llama-liquid-audio-server --parallel "${BUILD_JOBS}"
RUN mkdir -p /artifacts/lib /artifacts/provenance \
    && cp build/bin/llama-liquid-audio-server /artifacts/ \
    && find build -name '*.so*' -exec cp -P {} /artifacts/lib/ \; \
    && cp build/CMakeCache.txt /artifacts/provenance/ \
    && git archive --format=tar.gz HEAD -o /artifacts/provenance/source.tar.gz \
    && git rev-parse HEAD > /artifacts/provenance/source-revision.txt \
    && dpkg-query -W > /artifacts/provenance/build-packages.txt

FROM ${RUN_BASE} AS runtime
ARG SOURCE_REV=ec9d1fdd9cc18643c5e161b65b8053f6f6f34a4b
LABEL org.opencontainers.image.title="Liquid audio server" \
    org.opencontainers.image.revision="${SOURCE_REV}" \
    org.opencontainers.image.source="https://github.com/lopozz/lm-toolkit"
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libssl3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /artifacts/ /opt/liquid-audio/
ENV LD_LIBRARY_PATH=/opt/liquid-audio/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
RUN dpkg-query -W > /opt/liquid-audio/provenance/runtime-packages.txt
WORKDIR /opt/liquid-audio
USER 65532:65532
EXPOSE 8080
STOPSIGNAL SIGINT
ENTRYPOINT ["/opt/liquid-audio/llama-liquid-audio-server"]
CMD ["--help"]
