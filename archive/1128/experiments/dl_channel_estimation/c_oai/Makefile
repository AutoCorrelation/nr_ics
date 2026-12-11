CC      ?= gcc
CFLAGS  ?= -O3 -std=c99 -Wall -Wextra -Werror
LDFLAGS ?= -lm

SRCS = dlce_yednn.c yednn_weights.c test_yednn.c
BIN  = test_yednn

.PHONY: all clean test

all: $(BIN)

$(BIN): $(SRCS) dlce_yednn.h yednn_weights.h
	$(CC) $(CFLAGS) $(SRCS) -o $(BIN) $(LDFLAGS)

clean:
	rm -f $(BIN) test_in.bin test_out.bin
