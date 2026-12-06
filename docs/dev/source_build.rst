..  Licensed to the Apache Software Foundation (ASF) under one
    or more contributor license agreements.  See the NOTICE file
    distributed with this work for additional information
    regarding copyright ownership.  The ASF licenses this file
    to you under the Apache License, Version 2.0 (the
    "License"); you may not use this file except in compliance
    with the License.  You may obtain a copy of the License at

..    http://www.apache.org/licenses/LICENSE-2.0

..  Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an
    "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
    KIND, either express or implied.  See the License for the
    specific language governing permissions and limitations
    under the License.

Build from Source
=================

This guide provides instructions on how to build the TIRx package from source.
``uv sync`` creates the project ``.venv`` and installs the package in editable mode.

.. admonition:: Prerequisite
   :class: tip

   - Python: 3.10 or newer.
   - Compiler: a C++20-capable GCC, Clang, or MSVC toolchain.
   - Build tools: Git and uv.

Build the Python Package
------------------------

Download the source via:

.. code-block:: bash

   git clone --recursive https://github.com/apache/tvm-tirx
   cd tvm-tirx

.. note::

   Always clone with ``--recursive`` to pull submodules. If you already cloned
   without it, run:

   .. code-block:: bash

      git submodule update --init --recursive

Build the Python package with scikit-build-core, which drives CMake to compile
the C++ libraries and supplies CMake/Ninja when needed in the isolated build:

.. code-block:: bash

   uv sync --no-default-groups

The editable install reflects Python-only changes immediately without rebuilding.

**CMake flags** can be exported through ``CMAKE_ARGS`` before running the
install command. For example, to switch off the CUDA runtime (which is
automatically switched on when available):

.. code-block:: bash

   export CMAKE_ARGS="-DTVM_TIRX_USE_CUDA=OFF"

Available CMake options (see `CMakeLists.txt
<https://github.com/apache/tvm-tirx/blob/main/CMakeLists.txt>`__) include:

- ``TVM_TIRX_USE_LLVM`` -- Prefer the build Python's static LLVM SDK, or select an
  explicit ``LLVM_DIR`` / ``llvm-config`` command (default: ``ON``). ``OFF`` disables LLVM.
- ``TVM_TIRX_USE_CUDA`` -- Enable the CUDA runtime (default: ``AUTO``).
- ``TVM_TIRX_STRICT_FLOAT`` -- Build the compiler with preserved float equations and
  explicitly rounded CUDA lowering (default ``OFF``).
- ``TVM_TIRX_USE_METAL`` -- Enable the Metal runtime on macOS (default: ``OFF``).
- ``TVM_TIRX_USE_Z3`` -- Enable the Z3 solver (default: ``AUTO``).
- ``TVM_TIRX_USE_RUST`` -- Build the operators written in Rust (``rust/``) with cargo
  (default: ``AUTO``, which needs a cargo as new as the crate's ``rust-version`` and the crate's
  initialized TVM FFI submodule, with other dependencies from crates.io or cargo's cache).
- ``TVM_TIRX_BUILD_TESTS`` -- Build C++ tests (default: ``OFF``).

Verify the installation:

.. code-block:: bash

   uv run --no-sync python -c "import tvm_tirx; print(tvm_tirx.__version__)"
   uv run --no-sync tvm-tirx-config -h

.. tip::

   Use ``tvm-tirx-config`` to query include and link flags for external C++ projects:

   .. code-block:: bash

      uv run --no-sync tvm-tirx-config --includedir
      uv run --no-sync tvm-tirx-config --libfiles

   On Linux/macOS, query linker flags for the compiler or runtime libraries:

   .. code-block:: bash

      uv run --no-sync tvm-tirx-config --libs compiler      # Compiler and its dependencies
      uv run --no-sync tvm-tirx-config --libs runtime       # Core runtime
      uv run --no-sync tvm-tirx-config --libs runtime cuda  # Core and CUDA runtimes (CUDA build)
      uv run --no-sync tvm-tirx-config --ldflags            # Library search paths

Strict floating-point CUDA builds
--------------------------------

The default build keeps the stock arithmetic constructor, analyzer and CUDA literal
printing behavior. Select the build-wide strict option when a pipeline needs to retain
floating add, subtract, multiply and divide nodes from their original construction.
Integer and index folding is available in both builds.

.. code-block:: bash

   CMAKE_ARGS="-DTVM_TIRX_STRICT_FLOAT=ON -DTVM_TIRX_USE_CUDA=ON" \
     uv sync --no-default-groups --group test --group cuda --reinstall-package apache-tvm-tirx
   uv run --no-sync python -c "from tvm_tirx.backend.cuda.transform import strict_float_enabled; print(strict_float_enabled())"
   uv run --no-sync pytest -q tests/python/sym tests/python/ir tests/python/backend/cuda/codegen/test_strict_float.py

A strict pipeline explicitly applies
``tvm_tirx.backend.cuda.transform.LowerStrictFloat()(module)`` before normal TIRx lowering.
This selects rounded scalar FP16, BF16, FP32 and FP64 CUDA operations. The build also
emits finite FP64 literals in hexadecimal and converts binary64 literals directly to
FP16 or BF16. Pass ``--fmad=false``, ``--ftz=false``, ``--prec-div=true`` and
``--prec-sqrt=true`` in the CUDA target's ``backend_config["cuda"]["nvcc"]`` list.

The native pass exists only in the strict build. Requesting it from a default
build raises an error. NVCC 12.8 or newer enables the Blackwell PTX tests. The
word-level GPU test additionally requires an SM100 device. To exercise the
default behavior, rebuild with ``-DTVM_TIRX_STRICT_FLOAT=OFF`` and rerun the
same tests.

Build with CMake
----------------

Install only the build tools and SDKs, without installing the Python package,
then configure and build:

.. code-block:: bash

   uv sync --only-group build
   uv run --no-sync cmake -S . -B build_cpp -G Ninja -DCMAKE_BUILD_TYPE=Release
   uv run --no-sync cmake --build build_cpp --parallel

Build Wheels with Customized LLVM
---------------------------------

By default, builds use the pinned prebuilt LLVM/Z3 static SDK packages from
PyPI specified in ``pyproject.toml``; no manual SDK setup is needed.

An explicit ``LLVM_DIR`` or ``TVM_TIRX_USE_LLVM=/path/to/llvm-config`` selects
an external LLVM installation. Supply its development libraries and transitive
dependencies before building.

.. note::

   When building wheels for release, we recommend linking LLVM statically into
   the wheel to avoid conflicts with LLVM libraries used by other packages.
   Pass ``--link-static`` to ``llvm-config`` to enable this.

.. code-block:: bash

   CMAKE_ARGS="-DTVM_TIRX_USE_LLVM='/path/to/llvm-config --link-static'" uv build --wheel

For macOS wheels using the default SDK, set ``MACOSX_DEPLOYMENT_TARGET=14.0``.
See :doc:`ci_cd` for the publication toolchain configuration.

Troubleshooting
---------------

- **Rebuilding after C++ changes**: re-run ``uv sync --no-default-groups --reinstall-package apache-tvm-tirx``.
  Editable installs automatically reflect only Python changes.
- **Submodules missing**: run ``git submodule update --init --recursive`` from
  the repository root.

.. seealso::

   - :doc:`ci_cd`: Reproduce linters, unit tests, and wheel builds locally.
