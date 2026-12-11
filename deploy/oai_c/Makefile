CC ?= gcc
AR ?= ar

CFLAGS := -std=c99 -O3 -Wall -Wextra -Werror -Wpedantic -Iinclude
AVX2_FLAGS := -mavx2 -mfma
SCALAR_FLAGS := -mno-avx2 -mno-fma
LDFLAGS := -lm

BUILD_DIR := build
OBJ_AVX2_DIR := $(BUILD_DIR)/obj_avx2
OBJ_SCALAR_DIR := $(BUILD_DIR)/obj_scalar

SRCS := \
	src/nr_ssb_ce_common.c \
	src/nr_ssb_sp_frontend.c \
	src/nr_ssb_sp_sepmixer_v2.c \
	src/nr_ssb_mlp_mixer.c \
	src/nr_ssb_ce_oai_api.c

TEST_SRC := tests/test_c_equivalence.c
REF_TEST_SRC := tests/test_pytorch_ref.c

OBJS_AVX2 := $(patsubst src/%.c,$(OBJ_AVX2_DIR)/%.o,$(SRCS))
OBJS_SCALAR := $(patsubst src/%.c,$(OBJ_SCALAR_DIR)/%.o,$(SRCS))

LIB_AVX2_A := $(BUILD_DIR)/libnr_ssb_ce_oai_avx2.a
LIB_AVX2_SO := $(BUILD_DIR)/libnr_ssb_ce_oai_avx2.so
TEST_AVX2 := $(BUILD_DIR)/test_c_equivalence_avx2
REF_TEST_AVX2 := $(BUILD_DIR)/test_pytorch_ref_avx2

LIB_SCALAR_A := $(BUILD_DIR)/libnr_ssb_ce_oai_scalar.a
LIB_SCALAR_SO := $(BUILD_DIR)/libnr_ssb_ce_oai_scalar.so
TEST_SCALAR := $(BUILD_DIR)/test_c_equivalence_scalar
REF_TEST_SCALAR := $(BUILD_DIR)/test_pytorch_ref_scalar

.PHONY: all scalar test test_ref clean

all: $(LIB_AVX2_A) $(LIB_AVX2_SO) $(TEST_AVX2)

scalar: $(LIB_SCALAR_A) $(LIB_SCALAR_SO) $(TEST_SCALAR)

$(OBJ_AVX2_DIR) $(OBJ_SCALAR_DIR):
	mkdir -p $@

$(OBJ_AVX2_DIR)/%.o: src/%.c | $(OBJ_AVX2_DIR)
	$(CC) $(CFLAGS) $(AVX2_FLAGS) -fPIC -c $< -o $@

$(OBJ_SCALAR_DIR)/%.o: src/%.c | $(OBJ_SCALAR_DIR)
	$(CC) $(CFLAGS) $(SCALAR_FLAGS) -fPIC -c $< -o $@

$(LIB_AVX2_A): $(OBJS_AVX2)
	$(AR) rcs $@ $^

$(LIB_AVX2_SO): $(OBJS_AVX2)
	$(CC) $(CFLAGS) $(AVX2_FLAGS) -shared -o $@ $^ $(LDFLAGS)

$(TEST_AVX2): $(TEST_SRC) $(LIB_AVX2_A)
	$(CC) $(CFLAGS) $(AVX2_FLAGS) $< $(LIB_AVX2_A) -o $@ $(LDFLAGS)

$(LIB_SCALAR_A): $(OBJS_SCALAR)
	$(AR) rcs $@ $^

$(LIB_SCALAR_SO): $(OBJS_SCALAR)
	$(CC) $(CFLAGS) $(SCALAR_FLAGS) -shared -o $@ $^ $(LDFLAGS)

$(TEST_SCALAR): $(TEST_SRC) $(LIB_SCALAR_A)
	$(CC) $(CFLAGS) $(SCALAR_FLAGS) $< $(LIB_SCALAR_A) -o $@ $(LDFLAGS)

$(REF_TEST_AVX2): $(REF_TEST_SRC) $(LIB_AVX2_A)
	$(CC) $(CFLAGS) $(AVX2_FLAGS) $< $(LIB_AVX2_A) -o $@ $(LDFLAGS)

$(REF_TEST_SCALAR): $(REF_TEST_SRC) $(LIB_SCALAR_A)
	$(CC) $(CFLAGS) $(SCALAR_FLAGS) $< $(LIB_SCALAR_A) -o $@ $(LDFLAGS)

test: all scalar
	./$(TEST_AVX2)
	./$(TEST_SCALAR)

test_ref: all scalar $(REF_TEST_AVX2) $(REF_TEST_SCALAR)
	./$(REF_TEST_AVX2) tests/pytorch_ref_vectors.bin
	./$(REF_TEST_SCALAR) tests/pytorch_ref_vectors.bin

clean:
	rm -rf $(BUILD_DIR)
