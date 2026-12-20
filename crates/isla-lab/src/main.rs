//! ISLA v2 Dynamics (Stage 13.0+) laboratory runner: `verify`, `stage13_0`, `stage13_1`, or `all`.

mod dynamics;
mod verify;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let ok = match cmd.as_str() {
        "verify" => verify::run_verify(),
        "stage13_0" => dynamics::s13_0::run_stage13_0(),
        "stage13_1" => dynamics::s13_1::run_stage13_1(),
        "all" => {
            let v = verify::run_verify();
            let s130 = dynamics::s13_0::run_stage13_0();
            let s131 = dynamics::s13_1::run_stage13_1();
            v && s130 && s131
        }
        other => {
            eprintln!("Usage: isla-lab [verify|stage13_0|stage13_1|all] (got `{other}`)");
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
