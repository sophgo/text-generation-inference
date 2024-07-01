#!/bin/bash

set -e
set -o pipefail
trap 'echo "An error occurred. Exiting..."; exit 1;' ERR

TOP_PATH=$(dirname $0)
source ${TOP_PATH}/soph_envsetup.sh

text-generation-launcher "$@"