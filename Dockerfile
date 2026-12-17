ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /work
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY rolls rolls
COPY tools tools
COPY tests tests
COPY configs/base.json configs/debug.json configs/nuscenes.json configs/
ENV OMP_NUM_THREADS=1 PYTHONUTF8=1
CMD ["python", "-m", "unittest", "discover", "-s", "tests"]
