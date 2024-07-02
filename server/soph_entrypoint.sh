#!/bin/bash

TOP_PATH=$(dirname $0)
source ${TOP_PATH}/soph_envsetup.sh

text-generation-launcher "$@"