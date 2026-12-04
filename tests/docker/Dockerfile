# Clean-machine test: a bare Linux with Python 3.11, no GPU, no uv.
# Build from the repository root:
#   docker build -f tests/docker/Dockerfile -t photo-retouch-test .
#   docker run --rm photo-retouch-test
FROM python:3.11-slim
RUN useradd -m tester
USER tester
WORKDIR /home/tester/photo-retouch
COPY --chown=tester . .
RUN python3 skills/photo-retouch/install.py --check; test $? -eq 1
# CPU build of torch: the default Linux wheel bundles CUDA (~10 GB) that a container cannot use.
RUN python3 skills/photo-retouch/install.py --lite --sam vit_b --torch-index https://download.pytorch.org/whl/cpu
CMD ["python3", "tests/smoke_test.py"]
