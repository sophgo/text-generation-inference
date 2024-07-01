#!/bin/bash

set -e

IMAGE_NAME="soph_tgi"
IMAGE_TAG="0.1-slim"
DOCKERFILE="Dockerfile_sophon_slim"

COMMIT_ID=$(git rev-parse --short HEAD)

# clean docker image
if [ -n "$(docker images -q ${IMAGE_NAME}:${IMAGE_TAG} 2> /dev/null)" ]; then
    docker image rm ${IMAGE_NAME}:${IMAGE_TAG}
fi

# build & export docker image
docker build -f ${DOCKERFILE} -t ${IMAGE_NAME}:${IMAGE_TAG} .
docker save ${IMAGE_NAME}:${IMAGE_TAG} | bzip2 > docker-${IMAGE_NAME}-${IMAGE_TAG}-${COMMIT_ID}.tar.bz2

# clean docker iamge
if docker images -q ${IMAGE_NAME}:${IMAGE_TAG}; then
    docker image rm ${IMAGE_NAME}:${IMAGE_TAG}
fi
