#!/bin/sh
# Generate the Python protobuf and gRPC stubs into src/worker/generated/.
# The include mapping makes the generated modules import each other through
# the src.worker.generated package path.
set -eu
cd "$(dirname "$0")/.."
mkdir -p src/worker/generated
.venv/bin/python -m grpc_tools.protoc \
  -Isrc/worker/generated=proto \
  --python_out=. --grpc_python_out=. proto/worker.proto
