#!/bin/bash

MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-"200"}
ADDR=${ADDR:-"127.0.0.1"}
PORT=${PORT:-"8090"}

echo "[ADDR]: $ADDR, [PORT]: $PORT, [MAX_NEW_TOKENS]: $MAX_NEW_TOKENS"

requests=()

requests+=("What is Deep Learning?")
requests+=("Consider a scenario where an autonomous vehicle must make an ethical decision between two unavoidable outcomes: saving the passengers inside the vehicle or protecting pedestrians. Discuss how a large language model (LLM) could be integrated into the vehicle's decision-making system to assist with ethical considerations. What are the potential benefits and limitations of relying on an LLM for such critical decisions?")

for req in "${requests[@]}"
do
  echo "[Question]: $req"
  curl $ADDR:$PORT/generate_stream -X POST -d "{\"inputs\":\"${req}\",\"parameters\":{\"max_new_tokens\":${MAX_NEW_TOKENS}}}" -H 'Content-Type: application/json' &
done

wait
