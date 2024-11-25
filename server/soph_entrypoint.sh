#!/bin/bash

TOP_PATH=$(dirname $0)
source ${TOP_PATH}/soph_envsetup.sh

# workaround for tgi chat template bug
# ONLY FOR LLAMA
# ref: https://github.com/huggingface/text-generation-inference/issues/1545

# chat_template="{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if loop.index0 == 0 and system_message != false %}{% set content = '<<SYS>>\n' + system_message + '\n<</SYS>>\n\n' + message['content'] %}{% else %}{% set content = message['content'] %}{% endif %}{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' '  + content + ' ' + eos_token }}{% endif %}{% endfor %}"

# declare -A params

# parse_params() {
#     local key
#     local value

#     while [ $# -gt 0 ]; do
#         case "$1" in
#             --*=*)
#                 key="${1%%=*}"
#                 value="${1#*=}"
#                 params[$key]="$value"
#                 shift
#                 ;;
#             --*)
#                 key="$1"
#                 value="$2"
#                 params[$key]="$value"
#                 shift 2
#                 ;;
#             *)
#                 shift
#                 ;;
#         esac
#     done
# }

# parse_params "$@"

# tokenizer_exist=0
# model_id=''
# if [[ -n "${params[--tokenizer-config-path]}" ]]; then
#     tokenizer_exist=1
# fi
# if [[ -n "${params[--model-id]}" ]]; then
#     model_id="${params[--model-id]}"
# fi

# extra_args=''
# if [[ $tokenizer_exist -eq 0 ]]; then
#     jq --arg template "$chat_template" '. + {chat_template: $template}' "$model_id/tokenizer_config.json" > "$model_id/tokenizer_config.fix_chat.json"
#     extra_args="--tokenizer-config-path=$model_id/tokenizer_config.fix_chat.json"
# fi


# text-generation-launcher "$@" "$extra_args"

text-generation-launcher "$@"
