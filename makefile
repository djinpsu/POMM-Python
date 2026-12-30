CC ?= cc
CFLAGS ?= -O3 -fPIC
LIBS = -lm -pthread

all: libPOMM.so

libPOMM.so: libPOMM.o
	$(CC) -shared -o $@ $^ $(LIBS)

# -ffp-contract=off: the exact sampler must round alike on every machine.
libPOMM.o: libPOMM.c libPOMM.h pomm_exact_core.h
	$(CC) $(CFLAGS) -ffp-contract=off -c $< -o $@

clean:
	rm -f libPOMM.o libPOMM.so

.PHONY: all clean
