#!/bin/bash

#-DUSING_CUDA=ON -DSOC_MODE=OFF -DUSING_BACKEND_API=OFF -DUSING_MULTI_THREAD_ENGINE=ON -DDEBUG=ON -DUSING_CMODEL_TEST=ON -DUSING_MPI=ON -DUSING_SGDNN_TEST=ON

DOCKER_NAME=$1
echo DOCKER_NAME: $DOCKER_NAME

function gen_tpu1686 {
    local EXTRA_CONFIG=$1
    echo EXTRA_CONFIG: $EXTRA_CONFIG
    docker exec $DOCKER_NAME bash -c "\
        cd TPU1686
        source scripts/envsetup.sh sg2260
        export EXTRA_CONFIG=\"-DUSING_MULTI_THREAD_ENGINE=ON -DUSING_MPI=ON ${EXTRA_CONFIG}\"
        export PATH=/shared/tools/mpi/install/bin/:\$PATH
        export PATH=/usr/local/cuda/bin/:\$PATH
        rebuild_firmware_cmodel
        cp build/firmware_core/libcmodel_firmware.so build/firmware_core/libtpuv7_emulator.so"
}

function gen_tpuv7_runtime {
    local EXTRA_CONFIG=$1
    echo EXTRA_CONFIG: $EXTRA_CONFIG
    docker exec $DOCKER_NAME bash -c "\
        cd tpuv7-runtime
        rm -rf build
        mkdir -p build/emulator
        cd build/emulator
        cmake -DCMAKE_INSTALL_PREFIX=\$PWD/../install  -DUSING_CMODEL=ON ../.. ${EXTRA_CONFIG}
        make -j && make install"
}

function gen_tpu_train {
    local EXTRA_CONFIG=$1
    echo EXTRA_CONFIG: $EXTRA_CONFIG
    docker exec $DOCKER_NAME bash -c "\
        cd tpu-train
        source scripts/envsetup.sh sg2260 local
        new_clean
        new_build
        source scripts/sccl_envsetup.sh
        rebuild_sccl
        pushd collective_extension/
        python3 setup2260.py bdist_wheel --plat-name linux_x86_64
        popd"
}

function cp_tpuv7_to_tputrain {
    docker exec $DOCKER_NAME bash -c "\
        cp -av tpuv7-runtime/build/install/tpuv7-runtime-emulator_0.1.0/* tpu-train/third_party/tpuv7_runtime/tpuv7-emulator_0.1.0/"
}

function cp_tputrain_to_tgi {
    docker exec $DOCKER_NAME bash -c "\
        rm -rfv sophon-tgi/server/sophlib/sg2260/*
        mkdir -p sophon-tgi/server/sophlib/sg2260/tpuv7_runtime/
        cp -av tpu-train/build/Release/firmware_core/libcmodel.so sophon-tgi/server/sophlib/sg2260/
        cp -av tpu-train/dist/torch_tpu-* sophon-tgi/server/sophlib/sg2260/
        cp -av tpu-train/collective_extension/dist/sccl-* sophon-tgi/server/sophlib/sg2260/
        cp -av tpu-train/third_party/tpuv7_runtime/tpuv7-emulator_0.1.0/* sophon-tgi/server/sophlib/sg2260/tpuv7_runtime/
        cp -av tpu-train/collective_extension/third_party/tpudnn/ sophon-tgi/server/sophlib/sg2260/tpudnn/"
}

function cp_tpuv7_to_tgi {
    docker exec $DOCKER_NAME bash -c "\
        mkdir -p sophon-tgi/server/sophlib/sg2260/tpuv7_runtime/
        cp -av tpuv7-runtime/build/install/tpuv7-runtime-emulator_0.1.0/* sophon-tgi/server/sophlib/sg2260/tpuv7_runtime/"
}

function gen_sophlib {
    # gen_tpu1686 '-DUSING_CUDA=ON -DSOC_MODE=OFF -DUSING_BACKEND_API=OFF -DDEBUG=ON -DUSING_CMODEL_TEST=ON -DUSING_SGDNN_TEST=ON'
    gen_tpu1686 '-DDEBUG=ON'
    gen_tpuv7_runtime '-DUSING_DEBUG=ON'
    # gen_tpu1686
    # gen_tpuv7_runtime
    cp_tpuv7_to_tputrain
    gen_tpu_train
    cp_tputrain_to_tgi
}