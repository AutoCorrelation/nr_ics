CC      ?= gcc
CFLAGS  := -std=c11 -O3 -march=native -Wall -Wextra -Werror -Iinclude
LDFLAGS := -lm

LIB_SRCS := src/nr_ssb_mixer.c src/oai_nr_pbch_mixer_hook.c
LIB_OBJS := $(LIB_SRCS:.c=.o)
TARGET   := build/test_nr_ssb_mixer
TARGET_H := build/test_nr_ssb_mixer_static

.PHONY: all lib test test-static clean

all: lib $(TARGET)

lib: build/libnr_ssb_mixer.a

build:
	mkdir -p build

build/libnr_ssb_mixer.a: $(LIB_OBJS) | build
	ar rcs $@ $^

$(TARGET): $(LIB_OBJS) tests/test_nr_ssb_mixer.c | build
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

$(TARGET_H): $(LIB_OBJS) tests/test_nr_ssb_mixer.c | build
	$(CC) $(CFLAGS) -DUSE_STATIC_HEADERS -Iweights -o $@ $^ $(LDFLAGS)

test: $(TARGET)
	./$(TARGET) weights/spectral_delay_12x3_lrelu02.bin weights/phase_equiv_hybrid_lrelu02.bin tests/golden_vectors.bin

test-static: $(TARGET_H)
	./$(TARGET_H) weights/spectral_delay_12x3_lrelu02.bin weights/phase_equiv_hybrid_lrelu02.bin tests/golden_vectors.bin

clean:
	rm -rf build $(LIB_OBJS)
