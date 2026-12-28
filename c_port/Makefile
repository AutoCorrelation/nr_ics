CC      ?= gcc
CFLAGS  := -std=c11 -O3 -march=native -Wall -Wextra -Werror -Iinclude
LDFLAGS := -lm

LIB_SRCS     := src/nr_ssb_mixer.c src/oai_nr_pbch_mixer_hook.c
LIB_OBJS     := $(LIB_SRCS:.c=.o)
DCE_SRCS     := src/nr_ssb_delay_ce.c src/oai_nr_pbch_delay_ce_hook.c
DCE_OBJS     := $(DCE_SRCS:.c=.o)
TARGET       := build/test_nr_ssb_mixer
TARGET_H     := build/test_nr_ssb_mixer_static
TARGET_DCE   := build/test_nr_ssb_delay_ce
TARGET_DCE_H := build/test_nr_ssb_delay_ce_static

.PHONY: all lib test test-static test-delay-ce test-delay-ce-static clean

all: lib $(TARGET) $(TARGET_DCE)

lib: build/libnr_ssb_mixer.a build/libnr_ssb_delay_ce.a

build:
	mkdir -p build

build/libnr_ssb_mixer.a: $(LIB_OBJS) | build
	ar rcs $@ $^

build/libnr_ssb_delay_ce.a: $(DCE_OBJS) | build
	ar rcs $@ $^

$(TARGET): $(LIB_OBJS) tests/test_nr_ssb_mixer.c | build
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

$(TARGET_H): $(LIB_OBJS) tests/test_nr_ssb_mixer.c | build
	$(CC) $(CFLAGS) -DUSE_STATIC_HEADERS -Iweights -o $@ $^ $(LDFLAGS)

$(TARGET_DCE): $(DCE_OBJS) tests/test_nr_ssb_delay_ce.c | build
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

$(TARGET_DCE_H): $(DCE_OBJS) tests/test_nr_ssb_delay_ce.c | build
	$(CC) $(CFLAGS) -DUSE_STATIC_DCE_HEADER -Iweights -o $@ $^ $(LDFLAGS)

test: $(TARGET)
	./$(TARGET) weights/spectral_delay_12x3_lrelu02.bin weights/phase_equiv_hybrid_lrelu02.bin tests/golden_vectors.bin

test-static: $(TARGET_H)
	./$(TARGET_H) weights/spectral_delay_12x3_lrelu02.bin weights/phase_equiv_hybrid_lrelu02.bin tests/golden_vectors.bin

test-delay-ce: $(TARGET_DCE)
	./$(TARGET_DCE) weights/u1_wiener_dc_oai_lite.bin tests/golden_delay_ce_vectors.bin

test-delay-ce-static: $(TARGET_DCE_H)
	./$(TARGET_DCE_H) weights/u1_wiener_dc_oai_lite.bin tests/golden_delay_ce_vectors.bin

clean:
	rm -rf build $(LIB_OBJS) $(DCE_OBJS)
