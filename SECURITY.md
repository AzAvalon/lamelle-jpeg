# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately, through GitHub: **Security → Report a vulnerability** on
[AzAvalon/lamelle-jpeg](https://github.com/AzAvalon/lamelle-jpeg/security/advisories/new), or by
e-mail to [hicham.azimani1@gmail.com](mailto:hicham.azimani1@gmail.com). Do not open a public
issue.

Include what you can: the API involved, a minimal input, what happens (a crash, memory or CPU use,
an out-of-bounds access) and the version or commit.

## Supported versions

Fixes go to the latest release and to `develop`. There are no long-term branches.

## Scope

The decoder reads data that may be untrusted. In scope:

- crafted data that makes the decoder panic, crash the process, read or write out of bounds, or
  allocate or compute far beyond what the size of its input justifies;
- memory unsafety in the vector kernels (the only code allowed to use `unsafe`).

The fuzz targets (`fuzz/`) are the place to start reproducing an issue.
