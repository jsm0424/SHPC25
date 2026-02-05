#!/bin/bash

: ${NODES:=4}

salloc -N $NODES --partition class1 -w a00 --exclusive --gres=gpu:4   \
	mpirun --bind-to none -mca btl ^openib -npernode 4 \
		--oversubscribe -quiet \
		./main -v -w -n 1024 $@
