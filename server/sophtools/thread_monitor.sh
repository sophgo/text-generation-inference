#!/bin/bash

if [ $# -eq 0 ]; then
    echo "Usage: \$0 <pid>"
    exit 1
fi

pid=$1
task_dir="/proc/$pid/task"

if [ ! -d "$task_dir" ]; then
    echo "The directory $task_dir does not exist. Please provide a valid PID."
    exit 1
fi

echo "Thread IDs and Names for PID: $pid"

for tid_path in $task_dir/*; do
    tid=$(basename $tid_path)
    tname=$(cat "$tid_path/comm")
    echo "TID: $tid, Name: $tname"
done
