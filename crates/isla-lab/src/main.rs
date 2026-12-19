//! ISLA v2 Dynamics (Stage 13.0+) laboratory runner: `verify`, or `all`.

mod dynamics;
mod verify;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let ok = match cmd.as_str() {
        "verify" | "all" => verify::run_verify(),
        other => {
            eprintln!("Usage: isla-lab [verify|all] (got `{other}`)");
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
