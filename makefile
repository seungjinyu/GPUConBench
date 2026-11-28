.PHONY: all tcp shm shmr shms clean streamlit condasetup

CONDA_ENV ?= gpuconbench

all: tcp shm

tcp:
	@mkdir -p build
	go build -o build/gpuconbench ./cmd/demo

shm:
	@mkdir -p build
	go build -o build/shmbench ./cmd/shmbench

shmr:
	./build/shmbench receiver

shms:
	./build/shmbench sender

clean:
	rm -rf build

# Setup Conda
condasetup:
	conda env create -f environment.yml

streamlit:
	conda run --no-capture-output -n $(CONDA_ENV) python -m streamlit run analysis/unified/dashboard/app_step4.py --server.port 8508
