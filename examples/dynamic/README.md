# Dynamic Matrix Read

## Build

```bash
cmake -B build
cmake --build build
```

This also builds the converter, `build/distributed_mmio/mtxd_to_bmtxd`.

## Run

```bash
# Local read, walking forward and back through every timestamp
./build/main ../matrices/small.mtxd

# Distributed read (needs the binary format)
./build/distributed_mmio/mtxd_to_bmtxd ../matrices/small.mtxd -d
mpirun -np 4 --oversubscribe ./build/dmain ../matrices/small.bmtxd
```
