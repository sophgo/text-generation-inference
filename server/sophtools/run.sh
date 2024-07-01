# for rank in {0..7}; do
#     echo "    OMPI_COMM_WORLD_RANK=$rank  OMPI_COMM_WORLD_SIZE=8 DEBUG_MODE=ON CMODEL_FAST_EXEC=1 OMP_NUM_THREADS=1 MASTER_ADDR=0.0.0.0  MASTER_PORT=6000  RANK=$rank  WORLD_SIZE=8 nohup python3 -u tests/soph_test/test_whole_parallel.py >run_70b_local_$rank.log 2>&1 &"
#     OMPI_COMM_WORLD_RANK=$rank  OMPI_COMM_WORLD_SIZE=8 DEBUG_MODE=ON CMODEL_FAST_EXEC=1 OMP_NUM_THREADS=1 MASTER_ADDR=0.0.0.0  MASTER_PORT=6000  RANK=$rank  WORLD_SIZE=8 nohup python3 -u tests/soph_test/test_whole_parallel.py >run_70b_local_$rank.log 2>&1 &
# done

for rank in {0..7}; do
    script -c "OMPI_COMM_WORLD_RANK=$rank  OMPI_COMM_WORLD_SIZE=8 DEBUG_MODE=ON CMODEL_FAST_EXEC=1 OMP_NUM_THREADS=1 MASTER_ADDR=0.0.0.0  MASTER_PORT=6000  RANK=$rank  WORLD_SIZE=8 python3 -u tests/soph_test/test_whole_parallel.py" -f run_70b_local_$rank.log &
done