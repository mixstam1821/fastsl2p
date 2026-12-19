//! The `fastsl2p` command; all the work is in the library (src/cli.rs).

fn main() {
    let code = fastsl2p::cli::cli_main(std::env::args().skip(1).collect());
    std::process::exit(code);
}
