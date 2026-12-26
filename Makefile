# Every task of lamelle-jpeg, the same on a laptop and in CI: each CI job runs one or more of
# these targets. CONTRIBUTING.md lists the tools they need.

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

# The pinned nightly of the CI image (cargo-fuzz), else the latest
NIGHTLY ?= $(or $(RUST_NIGHTLY),nightly)

.PHONY: fmt lint lint-bench rules hack check-targets audit pre-commit test test-isa test-wasm parity test-baseline-cpu check-stack test-32bit fuzz-build fuzz asan msan miri coverage pull-corpus check-corpus bench bench-wasm bench-site bench-pages bench-preview bench-self bench-self-wasm bench-report

## Formats the code (`make lint` checks it).
fmt:
	cargo fmt --all

## rustfmt, clippy on every feature set (all, the default ones, none), rustdoc.
lint:
	cargo fmt --all --check
	cargo clippy -p lamelle-jpeg --all-targets --all-features -- -D warnings
	cargo clippy -p lamelle-jpeg --all-targets -- -D warnings
	cargo clippy -p lamelle-jpeg --all-targets --no-default-features -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc -p lamelle-jpeg --no-deps --all-features

## clippy on the bench crate (bench/).
lint-bench:
	cargo clippy -p lamelle-jpeg-bench --all-targets --all-features -- -D warnings

## The tests of the scripts: the bench site, the pull request report, the stack check (no build).
rules:
	cd bench/ci && python3 -m unittest -q test_pages test_ab
	cd tools && python3 -B -m unittest -q test_stack_guard

## Every Cargo feature builds alone.
hack:
	cargo hack check -p lamelle-jpeg --each-feature --no-dev-deps

## The other targets build: WebAssembly with SIMD (and relaxed-simd) and without, Linux and Apple
## arm64.
check-targets:
	rustup target add wasm32-unknown-unknown aarch64-unknown-linux-gnu aarch64-apple-darwin
	cargo clippy -p lamelle-jpeg --all-features --target wasm32-unknown-unknown -- -D warnings
	RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo clippy -p lamelle-jpeg --all-features --target wasm32-unknown-unknown -- -D warnings
	RUSTFLAGS="-C target-feature=-simd128" cargo check -p lamelle-jpeg --all-features --target wasm32-unknown-unknown
	cargo clippy -p lamelle-jpeg --all-features --target aarch64-unknown-linux-gnu -- -D warnings
	cargo clippy -p lamelle-jpeg --all-features --target aarch64-apple-darwin -- -D warnings

## cargo-deny (deny.toml): advisories (RustSec), licences, duplicate crates and sources of the
## workspace; the RustSec advisories of fuzz/Cargo.lock (the fuzz targets, not distributed).
audit:
	cargo deny --workspace check
	cargo deny --manifest-path fuzz/Cargo.toml check advisories

## The commit hooks on the whole tree (.pre-commit-config.yaml).
pre-commit:
	CI=1 uvx prek@0.5.12 run --all-files --show-diff-on-failure

## Unit and integration tests (every feature, then the default ones: AVX2 at best on x86-64, then
## without the vector kernels: no unsafe code), then the doc tests.
test:
	cargo nextest run -p lamelle-jpeg --all-features --no-fail-fast
	cargo nextest run -p lamelle-jpeg --no-fail-fast
	cargo nextest run -p lamelle-jpeg --no-default-features --no-fail-fast
	cargo test -p lamelle-jpeg --doc --all-features

## The tests with the vector kernels capped at each instruction set below the processor's best
## (LAMELLE_JPEG_SIMD): on x86-64, scalar, SSE2 and AVX2 besides the best.
ISAS ?= $(if $(filter x86_64,$(shell uname -m)),scalar sse2 avx2,scalar)
test-isa:
	for isa in $(ISAS); do LAMELLE_JPEG_SIMD=$$isa cargo nextest run -p lamelle-jpeg --all-features --no-fail-fast; done

## Node.js 24 or newer runs the WebAssembly targets (the only runtime measured and tested).
NODE_CHECK = node -e 'if (+process.versions.node.split(".")[0] < 24) { console.error("Node.js 24 or newer is needed, found " + process.version); process.exit(1) }'

## The tests compiled to WebAssembly (wasm32-wasip1), with SIMD, with SIMD and relaxed-simd, and
## without, run by Node.js 24.
test-wasm:
	$(NODE_CHECK)
	rustup target add wasm32-wasip1
	for simd in +simd128 +simd128,+relaxed-simd -simd128; do \
		CARGO_TARGET_WASM32_WASIP1_RUNNER="node $(CURDIR)/tools/wasi-run.mjs" RUSTFLAGS="-C target-feature=$$simd" \
			cargo test --release -p lamelle-jpeg --all-features --target wasm32-wasip1 || exit 1; \
	done

## Pixels against libjpeg-turbo (the turbojpeg crate, built from source: needs cmake and nasm) on
## the synthetic files and on the directories of LAMELLE_JPEG_CORPUS (`:`-separated; real tiles
## are not in the repository), in every format and at every scale, at each ISA cap of ISAS too.
parity:
	cargo test --profile ci -p lamelle-jpeg-bench --test parity
	for isa in $(ISAS); do LAMELLE_JPEG_SIMD=$$isa cargo test --profile ci -p lamelle-jpeg-bench --test parity; done

## x86-64 without the repository's x86-64-v3 default (.cargo/config.toml).
test-baseline-cpu: check-stack
	RUSTFLAGS="-C target-cpu=x86-64" cargo nextest run -p lamelle-jpeg --all-features --no-fail-fast

## The AVX2 and AVX-512 kernels keep no vector on the stack where it could cross a cache line. For
## the x86-64 baseline, where they are the only functions with vectors of 32 bytes or more: with
## x86-64-v3, the compiler also vectorises other code, which is neither aligned nor checked.
check-stack:
	RUSTFLAGS="-C target-cpu=x86-64" CARGO_PROFILE_RELEASE_LTO=off cargo build --release --locked -p lamelle-jpeg --features avx512 --target-dir target/check-stack
	tools/stack-guard.py --avx512 target/check-stack/release/liblamelle_jpeg.rlib

## The tests on i686 Linux, a 32-bit target (needs gcc-multilib).
test-32bit:
	cargo nextest run -p lamelle-jpeg --target i686-unknown-linux-gnu --all-features --no-fail-fast

# The machine's target: cargo-fuzz builds for its own target by default, which is musl when it was
# installed as a static binary (as in the CI image)
HOST := $(shell rustc -vV | sed -n 's/^host: //p')

## Every fuzz target builds (nightly, AddressSanitizer). The seeds and regressions replay in a
## normal test (fuzzing::tests).
fuzz-build:
	cargo +$(NIGHTLY) fuzz build -a --target $(HOST)

## One fuzz target (FUZZ_TARGET: decode, tables, reuse, differential, header or crop) for FUZZ_SECONDS, from
## its seeds (differential: those of decode) and the corpus of earlier runs (fuzz/corpus/<target>).
## Failing inputs go to fuzz/artifacts/<target>. LAMELLE_JPEG_SIMD caps the instruction set.
FUZZ_SECONDS ?= 60
FUZZ_TARGET ?= decode
FUZZ_SEEDS = $(if $(filter differential,$(FUZZ_TARGET)),decode,$(FUZZ_TARGET))
fuzz:
	mkdir -p fuzz/corpus/$(FUZZ_TARGET)
	cargo +$(NIGHTLY) fuzz run -a --target $(HOST) $(FUZZ_TARGET) \
		fuzz/corpus/$(FUZZ_TARGET) fuzz/seeds/$(FUZZ_SEEDS) -- \
		-max_total_time=$(FUZZ_SECONDS) -rss_limit_mb=2048 -max_len=65536 -timeout=30

## The tests under AddressSanitizer (nightly): the Rust code and its standard library
## instrumented (-Zbuild-std); --target keeps build scripts uninstrumented. Out-of-bounds loads
## and stores of the vector kernels show here.
asan:
	RUSTFLAGS="-Zsanitizer=address" CARGO_PROFILE_DEV_DEBUG=line-tables-only ASAN_OPTIONS=detect_leaks=1 \
		cargo +$(NIGHTLY) nextest run --profile asan -p lamelle-jpeg --all-features --no-fail-fast \
		-Zbuild-std --target $(HOST)

## The same under MemorySanitizer: reads of uninitialised memory.
msan:
	LAMELLE_TEST_REDUCED=1 RUSTFLAGS="-Zsanitizer=memory -Zsanitizer-memory-track-origins" CARGO_PROFILE_DEV_DEBUG=line-tables-only \
		cargo +$(NIGHTLY) nextest run --profile msan -p lamelle-jpeg --all-features --no-fail-fast \
		-Zbuild-std --target $(HOST)

## Miri (nightly) on the unit tests, the vector kernels' included (Miri runs SSE2 and AVX2
## intrinsics): undefined behaviour in the unsafe code. Under Miri the tests take fewer inputs.
miri:
	MIRIFLAGS=-Zmiri-disable-isolation cargo +$(NIGHTLY) miri nextest run --profile miri -p lamelle-jpeg --lib \
		--all-features --no-fail-fast

## Coverage of the tests (cargo-llvm-cov), as lcov.info.
coverage:
	cargo llvm-cov clean --workspace
	CARGO_PROFILE_DEV_DEBUG=0 cargo llvm-cov nextest -p lamelle-jpeg --all-features --lcov --output-path lcov.info

# The corpora of the benchmark and of `make parity`: the prefix codecs/jpeg/ of the slide bucket of
# lamelle (Cloudflare R2, read with the AWS CLI and the AWS_* variables), one directory per corpus,
# each file with its SHA-256 in bench/corpus.tsv.
# the bucket of the corpora (CI: the variable R2_BUCKET)
R2_BUCKET ?=
CORPUS_BUCKET ?= s3://$(R2_BUCKET)/codecs/jpeg
CORPUS_DIR ?= $(CURDIR)/.corpus
BENCH_OUT ?= $(CURDIR)/target/bench
BENCH_WASM_OUT ?= $(CURDIR)/target/bench-wasm
BENCH_ROUNDS ?= 7
BENCH_REPS ?= 5
BENCH_CORPORA ?= svs philips ndpi bif rgb gray progressive
# one core: the second when there is one (the first takes the interrupts)
BENCH_CPU ?= $(shell [ "$$(nproc)" -gt 1 ] && echo 1 || echo 0)

## Downloads the corpora to CORPUS_DIR, then checks them.
pull-corpus:
	test -n "$(R2_BUCKET)" || { echo "R2_BUCKET: the bucket of the corpora" >&2; exit 1; }
	mkdir -p $(CORPUS_DIR)
	aws s3 sync --only-show-errors --size-only $(CORPUS_BUCKET)/ $(CORPUS_DIR)/
	$(MAKE) check-corpus

## Every file of bench/corpus.tsv is in CORPUS_DIR, with its SHA-256.
check-corpus:
	cd $(CORPUS_DIR) && grep -v '^#' $(CURDIR)/bench/corpus.tsv | awk -F'\t' '{print $$2 "  " $$1}' \
		| sha256sum --check --quiet

## The benchmark (bench/README.md), one run on core BENCH_CPU: every decoder on each corpus of
## BENCH_CORPORA, RGB into a buffer, pixels checked against libjpeg-turbo first. Results in
## BENCH_OUT.
bench:
	cargo build --release --locked -p lamelle-jpeg-bench
	taskset -c $(BENCH_CPU) target/release/lamelle-jpeg-bench run --rounds $(BENCH_ROUNDS) --reps $(BENCH_REPS) \
		$(foreach c,$(BENCH_CORPORA),--corpus $(c)=$(CORPUS_DIR)/$(c)) \
		--flags "$$(rustc -V), RUSTFLAGS from .cargo/config.toml" --out $(BENCH_OUT)

## The same on WebAssembly (wasm32-wasip1) under Node.js 24 (tools/wasi-run.mjs): lamelle-jpeg with
## simd128, with simd128 and relaxed-simd, and without either, zune-jpeg and petunia-jpeg. External
## decoders of the native harness (pixels checked against libjpeg-turbo's hashes), scenario
## "rgb wasm32". Results in BENCH_WASM_OUT. A side: <id>:<wasm>:<decoder>.
WASM_BENCH = target/wasm32-wasip1/release/lamelle-jpeg-bench.wasm
WASM_BENCH_SCALAR = target/wasm-scalar/wasm32-wasip1/release/lamelle-jpeg-bench.wasm
WASM_BENCH_RELAXED = target/wasm-relaxed/wasm32-wasip1/release/lamelle-jpeg-bench.wasm
WASM_DECODERS = lamelle-jpeg@simd lamelle-jpeg@relaxed lamelle-jpeg@scalar zune-jpeg petunia-jpeg
WASM_SIDES = lamelle-jpeg@simd:$(WASM_BENCH):lamelle-jpeg \
	lamelle-jpeg@relaxed:$(WASM_BENCH_RELAXED):lamelle-jpeg \
	lamelle-jpeg@scalar:$(WASM_BENCH_SCALAR):lamelle-jpeg \
	zune-jpeg:$(WASM_BENCH):zune-jpeg petunia-jpeg:$(WASM_BENCH):petunia-jpeg
bench-wasm:
	$(NODE_CHECK)
	rustup target add wasm32-wasip1
	cargo build --release --locked -p lamelle-jpeg-bench
	RUSTFLAGS="-C target-feature=+simd128" cargo build --release --locked -p lamelle-jpeg-bench --target wasm32-wasip1
	RUSTFLAGS="-C target-feature=-simd128" cargo build --release --locked -p lamelle-jpeg-bench --target wasm32-wasip1 --target-dir target/wasm-scalar
	RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release --locked -p lamelle-jpeg-bench --target wasm32-wasip1 --target-dir target/wasm-relaxed
	mkdir -p $(BENCH_WASM_OUT)/bin
	for side in $(WASM_SIDES); do \
		IFS=: read -r id wasm decoder <<< "$$side"; \
		printf '#!/bin/sh\nexec node --no-warnings %s %s external %s "$$@"\n' \
			$(CURDIR)/tools/wasi-run.mjs $(CURDIR)/$$wasm $$decoder > $(BENCH_WASM_OUT)/bin/$$id; \
		chmod +x $(BENCH_WASM_OUT)/bin/$$id; \
	done
	taskset -c $(BENCH_CPU) target/release/lamelle-jpeg-bench run --decoders none \
		--scenario "rgb wasm32" --rounds $(BENCH_ROUNDS) --reps $(BENCH_REPS) \
		$(foreach c,$(BENCH_CORPORA),--corpus $(c)=$(CORPUS_DIR)/$(c)) \
		$(foreach d,$(WASM_DECODERS),--external $(d)=$(BENCH_WASM_OUT)/bin/$(d)) \
		--flags "$$(rustc -V), wasm32-wasip1 (+simd128 / +simd128,+relaxed-simd / -simd128), Node.js $$(node -v)" --out $(BENCH_WASM_OUT)

## The bench site from BENCH_OUT alone (no history), in target/site, as bench-pages writes it.
bench-site:
	rm -rf target/site-artifacts && mkdir -p target/site-artifacts/extra-0-1-bench-local
	cp $(BENCH_OUT)/summary.json target/site-artifacts/extra-0-1-bench-local/
	python3 -I bench/ci/pages.py --artifacts target/site-artifacts --site "" --out target/site \
		--sha $$(git rev-parse HEAD) --ref develop --event local --run-url local \
		--date "$$(git show -s --format=%cI HEAD)" --message "$$(git show -s --format=%s HEAD)"

## The bench site of a CI run (bench.yml's pages job): the summaries under `artifacts`, added to the
## runs of the live site SITE, in `site`. REF (develop or the release tag) and RUN_URL name the run.
bench-pages:
	python3 -I bench/ci/pages.py --artifacts artifacts --site "$$SITE/" --out site \
		--sha "$$(git rev-parse HEAD)" --ref "$$REF" --event "$$GITHUB_EVENT_NAME" --run-url "$$RUN_URL" \
		--date "$$(git show -s --format=%cI HEAD)" --message "$$(git show -s --format=%s HEAD)"

# A/B (bench/README.md, "Pull requests"): this tree against BASE, the decoder of lamelle alone (no
# other library), both builds as externals of one `run`: each round measures base, pr, pr, base
# (second pass: `.2`) so that the order does not favour a side. A row's variant is
# <side>-<kernel>[.2]; bench/ci/ab.py reports PR / base, flagged only past a noise bound.
BASE ?= HEAD^1
BENCH_SELF_OUT ?= $(CURDIR)/target/bench-self
BENCH_SELF_ROUNDS ?= 5
BENCH_SELF_REPS ?= 3
BENCH_SELF_CORPORA ?= svs philips progressive
SELF_RUN = taskset -c $(BENCH_CPU) target/release/lamelle-jpeg-bench run --decoders none --rounds $(BENCH_SELF_ROUNDS) \
	--reps $(BENCH_SELF_REPS) $(foreach c,$(BENCH_SELF_CORPORA),--corpus $(c)=$(CORPUS_DIR)/$(c))
# BASE checked out in BENCH_SELF_OUT/base-src (a worktree, removed once built)
SELF_BASE_SRC = rm -rf $(BENCH_SELF_OUT) && mkdir -p $(BENCH_SELF_OUT)/bin && git worktree prune \
	&& git worktree add --detach $(BENCH_SELF_OUT)/base-src $(BASE)
SELF_REPORT = python3 -I bench/ci/ab.py $(BENCH_SELF_OUT) > $(BENCH_SELF_OUT)/ab.md; cat $(BENCH_SELF_OUT)/ab.md

## self: the SIMD and the scalar kernels of this tree against BASE (`simd` is AVX2 on x86-64; where
## both builds have AVX-512 kernels for this processor, also `avx512`), on core BENCH_CPU, BENCH_SELF_CORPORA.
## Results and ab.md in BENCH_SELF_OUT.
bench-self:
	$(SELF_BASE_SRC)
	cd $(BENCH_SELF_OUT)/base-src && CARGO_TARGET_DIR=$(BENCH_SELF_OUT)/base-target cargo build --release --locked -p lamelle-jpeg-bench
	git worktree remove --force $(BENCH_SELF_OUT)/base-src
	cargo build --release --locked -p lamelle-jpeg-bench
	args=(); kernels="simd scalar"; \
	levels=$$(for t in target $(BENCH_SELF_OUT)/base-target; do env -u LAMELLE_JPEG_SIMD $$t/release/lamelle-jpeg-bench level 2>/dev/null || true; done | xargs); \
	if [ "$$levels" = "avx512 avx512" ]; then kernels="simd avx512 scalar"; fi; \
	for k in $$kernels; do \
		env="LAMELLE_JPEG_SIMD=$${k/simd/avx2}"; \
		for p in base: pr: pr:.2 base:.2; do \
			side=$${p%%:*}; id="lamelle-jpeg@$$side-$$k$${p#*:}"; bin=$(BENCH_SELF_OUT)/base-target/release/lamelle-jpeg-bench; \
			[ $$side = pr ] && bin=$(CURDIR)/target/release/lamelle-jpeg-bench; \
			printf '#!/bin/sh\nexec env %s %s external lamelle-jpeg "$$@"\n' "$$env" "$$bin" > "$(BENCH_SELF_OUT)/bin/$$id"; \
			chmod +x "$(BENCH_SELF_OUT)/bin/$$id"; args+=(--external "$$id=$(BENCH_SELF_OUT)/bin/$$id"); \
		done; \
	done; \
	$(SELF_RUN) "$${args[@]}" --flags "$$(rustc -V), base $(BASE)" --out $(BENCH_SELF_OUT)
	$(SELF_REPORT)

## The same on WebAssembly: the three builds (simd128, simd128 with relaxed-simd, neither) of this
## tree and of BASE, under Node.js 24. Results and ab.md in BENCH_SELF_OUT.
bench-self-wasm:
	$(NODE_CHECK)
	rustup target add wasm32-wasip1
	$(SELF_BASE_SRC)
	cargo build --release --locked -p lamelle-jpeg-bench
	for k in simd:+simd128 relaxed:+simd128,+relaxed-simd scalar:-simd128; do \
		(cd $(BENCH_SELF_OUT)/base-src && RUSTFLAGS="-C target-feature=$${k#*:}" CARGO_TARGET_DIR=$(BENCH_SELF_OUT)/base-wasm-$${k%%:*} \
			cargo build --release --locked -p lamelle-jpeg-bench --target wasm32-wasip1); \
		RUSTFLAGS="-C target-feature=$${k#*:}" cargo build --release --locked -p lamelle-jpeg-bench --target wasm32-wasip1 \
			--target-dir $(BENCH_SELF_OUT)/pr-wasm-$${k%%:*}; \
	done
	git worktree remove --force $(BENCH_SELF_OUT)/base-src
	args=(); \
	for k in simd relaxed scalar; do \
		for p in base: pr: pr:.2 base:.2; do \
			side=$${p%%:*}; id="lamelle-jpeg@$$side-$$k$${p#*:}"; \
			printf '#!/bin/sh\nexec node --no-warnings %s %s external lamelle-jpeg "$$@"\n' $(CURDIR)/tools/wasi-run.mjs \
				"$(BENCH_SELF_OUT)/$$side-wasm-$$k/wasm32-wasip1/release/lamelle-jpeg-bench.wasm" > "$(BENCH_SELF_OUT)/bin/$$id"; \
			chmod +x "$(BENCH_SELF_OUT)/bin/$$id"; args+=(--external "$$id=$(BENCH_SELF_OUT)/bin/$$id"); \
		done; \
	done; \
	$(SELF_RUN) --scenario "rgb wasm32" "$${args[@]}" \
		--flags "$$(rustc -V), wasm32-wasip1, Node.js $$(node -v), base $(BASE)" --out $(BENCH_SELF_OUT)
	$(SELF_REPORT)

## The comment of a pull request (bench.yml's report job): the self runs under `artifacts`, in
## ab.md. SHA and RUN_URL name the commit and the run.
bench-report:
	python3 -I bench/ci/ab.py artifacts --expected arm64,x86-64,wasm --sha "$$SHA" --run-url "$$RUN_URL" > ab.md

## Serves target/site on PORT (default 18767).
PORT ?= 18767
bench-preview:
	cd target/site && python3 -m http.server $(PORT)
