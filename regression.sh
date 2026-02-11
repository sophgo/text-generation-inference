#!/bin/bash

PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
echo PIP_INDEX_URL: ${PIP_INDEX_URL}

IMAGE_ID="soph_tgi:$(uuidgen)"
DOCKERFILE="Dockerfile_sophon_slim"

TGI_SERVER_TIMEOUT=1800 # 0.5h
REQUEST_TIMEOUT=3600 # 1h
MAX_NEW_TOKENS=20

function start_tgi_container() {
    local image_id=$1
    local port=$2
    docker run -td -p ${port}:80 -v $(pwd)/../dataset/:/data ${image_id} --model-id /data/llama-2-7b-chat-hf
}

function clean_container() {
    local container_id="$1"
    docker inspect $container_id &> /dev/null
    if [ $? -eq 0 ]; then
        local container_status=$(docker inspect --format='{{.State.Status}}' $container_id)
        if [ "$container_status" = "running" ]; then
            docker stop "$container_id" > /dev/null
        fi
        docker rm "$container_id" > /dev/null
        echo "Container $container_id is stoped and removed."
    else
        echo "Container $container_id does not exist, nothing to do."
    fi
}

function clean_image() {
    local image_id="$1"
    local containers=$(docker ps -a -q --filter "ancestor=$image_id")
    if [ -n "$containers" ]; then
        docker stop $containers
        docker rm $containers
    else
        echo "No containers found for image $image_id."
    fi
    docker image rm $image_id
}

function post_and_check() {
    local port="$1"
    local question="$2"
    local answer="$3"
    json_results=$(curl 127.0.0.1:${port}/generate --max-time ${REQUEST_TIMEOUT} -X POST -d "{\"inputs\":\"${question}\",\"parameters\":{\"max_new_tokens\":${MAX_NEW_TOKENS}}}" -H 'Content-Type: application/json')
    results=$(echo "$json_results" | sed -n 's/.*"generated_text":"\([^"]*\)".*/\1/p')
    echo "TGI results: ${results}"
    if [ "$results" = "$answer" ]; then
        echo "### CHECK SUCCESS: TGI got correct answer! ###"
        return 0
    else
        echo "### CHECK FAILED: TGI got wrong answer! ###"
        echo "Correct answer is: ${answer}"
        return 1
    fi
}

# get avaliable port between 8090-9090
function get_availed_port() {
    for port in $(seq 8090 9090); do
        if ! ss -tuln | grep -q ":$port "; then
            echo $port
            return 0
        fi
    done
    return 1
}

function wait_tgi_ready() {
    local container_id=$1
    if [[ -z "$container_id" ]]; then
        echo "container id should be specified."
        return 1
    fi

    for ((attempt=1; attempt<=${TGI_SERVER_TIMEOUT}; attempt++)); do
        if docker logs --details "$container_id" 2>&1 | grep -q 'Connected'; then
            echo "TGI server ready."
            return 0
        fi
        sleep 1
    done
    echo "TGI server start failed."
    return 1
}


# build docker image
docker build --build-arg PIP_INDEX_URL=${PIP_INDEX_URL} -f ${DOCKERFILE} -t ${IMAGE_ID} .

# get avaliable port
port=$(get_availed_port)

# start TGI server
CONTAINER_ID=$(start_tgi_container "$IMAGE_ID" "$port")
echo "TGI server started at container: ${CONTAINER_ID}"
wait_tgi_ready "$CONTAINER_ID"

# post req and check answer
question="What is Deep Learning?"
answer="\n\nDeep learning is a subset of machine learning that involves the use of artificial neural networks to"
post_and_check "$port" "$question" "$answer"
res=$?

# clean
clean_container "$CONTAINER_ID"
clean_image "$IMAGE_ID"

docker builder prune -f 2>/dev/null || true
docker image prune -f 2>/dev/null || true

exit $res
