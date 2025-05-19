#!/bin/bash

port=8020
# python3 prefix_test.py --questions_file long_question_0.txt --port 8020
# script -f -c "python3 prefix_test.py --questions_file long_question_0.txt --port 8020" output_Question_0.log
for ((i=0; i<=4; i++))
do
    script -f -c "python3 prefix_test.py --questions_file long_question_$i.txt --port $port" output_Question_$i.log
done