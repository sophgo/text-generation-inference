# debug
# for rank in {0..7}; do
#     docker exec \
#     -e "TENSOR_DUMP=OFF" \
#     -e "DECODE_TOKEN_LEN=3" \
#     -e "OMPI_COMM_WORLD_RANK=$rank" \
#     -e "OMPI_COMM_WORLD_SIZE=8" \
#     -e "DEBUG_MODE=ON" \
#     -e "CMODEL_FAST_EXEC=1" \
#     -e "OMP_NUM_THREADS=1" \
#     -e "MASTER_ADDR=0.0.0.0" \
#     -e "MASTER_PORT=6000" \
#     -e "RANK=$rank" \
#     -e "WORLD_SIZE=8" \
#     ttt_tgi_70b bash -c "script -c \" bash -c \\\" cd server && source soph_envsetup.sh && python3 -u tests/soph_test/test_whole_parallel.py \\\" \" -f run_70b_local_$rank.log &" &
# done

# whole model test case
for rank in {0..7}; do
    docker exec \
    -e "TENSOR_DUMP=OFF" \
    -e "DECODE_TOKEN_LEN=10" \
    -e "OMPI_COMM_WORLD_RANK=$rank" \
    -e "OMPI_COMM_WORLD_SIZE=8" \
    -e "DEBUG_MODE=OFF" \
    -e "CMODEL_FAST_EXEC=1" \
    -e "OMP_NUM_THREADS=1" \
    -e "MASTER_ADDR=0.0.0.0" \
    -e "MASTER_PORT=6000" \
    -e "RANK=$rank" \
    -e "WORLD_SIZE=8" \
    ttt_tgi_70b bash -c "script -c \" bash -c \\\" cd server && source soph_envsetup.sh && python3 -u tests/soph_test/test_whole_parallel.py \\\" \" -f run_70b_local_$rank.log &" &
done

wait