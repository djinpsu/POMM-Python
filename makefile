CC ?= cc
CFLAGS ?= -O3 -fPIC
LIBS = -lm -pthread

all: libPOMM.so

libPOMM.so: libPOMM.o
	$(CC) -shared -o $@ $^ $(LIBS)

libPOMM.o: libPOMM.c libPOMM.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f libPOMM.o libPOMM.so

.PHONY: all clean
