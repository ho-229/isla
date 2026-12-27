//! ISLA v2 Dynamics (Stage 14.0+) laboratory runner: `verify`, `stage14_0`, or `all`.

mod dynamics;
mod verify;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let ok = match cmd.as_str() {
        "verify" => verify::run_verify(),
        "stage14_0" => dynamics::s14_0::run_stage14_0(),
        "all" => {
            let v = verify::run_verify();
            let s140 = dynamics::s14_0::run_stage14_0();
            v && s140
        }
        other => {
            eprintln!("Usage: isla-lab [verify|stage14_0|all] (got `{other}`)");
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
