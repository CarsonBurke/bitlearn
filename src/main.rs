//! bitlearn command-line entrypoint.

mod cli;

fn main() -> anyhow::Result<()> {
    cli::run()
}
