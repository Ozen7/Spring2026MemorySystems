CXX := nvcc
HSMU := hsmu

# Match the existing HSMU build flags.
# Adjust -arch/-code for your GPU (sm_86 = Ampere: A100, RTX 3090, etc.)
# Adjust CUB include path if using a different CUDA version.
CXXFLAGS := -arch=compute_86 -code=sm_86 -O3 \
            -Xcompiler -lrt -lcudart -lcusparse \
            -I$(HSMU)/inc -I$(HSMU)/src

TARGET := pim_benchmark

# Two translation units: benchmark.cu (our code) and nhc_baseline_wrapper.cu
# (pulls in full NHC kernel chain). Separate TUs prevent symbol collisions.
OBJS := benchmark.o nhc_baseline_wrapper.o

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

benchmark.o: benchmark.cu pim_common.cuh expand_rowwise.cuh expand_outer.cuh streaming.cuh nhc_baseline.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

nhc_baseline_wrapper.o: nhc_baseline_wrapper.cu nhc_baseline.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(TARGET) $(OBJS)

.PHONY: clean
