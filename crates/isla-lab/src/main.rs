//! ISLA v2 laboratory runner: `verify`, `stage1..stage7`, `stage7_1`, `stage8_0`, `stage8_1`, `stage8_2`, `stage9`, `stage9_1`, `stage10`, `stage10_1`, `stage11_0`, `stage11_1`, `stage11_2`, `stage12`, `stage12_1`, `stage12_2`, `stage12_3`, `stage12_4`, `stage12_5`, `stage12_6`, `stage12_7`, `behavior`, `probes`, `blind`, or `all`.

mod behavior;
mod blind;
mod dynamics;
mod probes;
mod relation_stages;
mod stage11;
mod symbolic;
mod verify;

use relation_stages::{
    stage7, stage7_1, stage8_0, stage8_1, stage8_2, stage9, stage9_1, stage10, stage10_1,
};
use stage11::{s11_0 as stage11_0, s11_1 as stage11_1, s11_2 as stage11_2};
use symbolic::{stage1, stage2, stage3, stage4, stage5, stage6};

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let ok = match cmd.as_str() {
        "verify" => verify::run_verify(),
        "stage1" => stage1::run_stage1(),
        "stage2" => stage2::run_stage2(),
        "stage3" => stage3::run_stage3(),
        "stage4" => stage4::run_stage4(),
        "stage5" => stage5::run_stage5(),
        "stage6" => stage6::run_stage6(),
        "stage7" => stage7::run_stage7(),
        "stage7_1" => stage7_1::run_stage7_1(),
        "stage8_0" => stage8_0::run_stage8_0(),
        "stage8_1" => stage8_1::run_stage8_1(),
        "stage8_2" => stage8_2::run_stage8_2(),
        "stage9" => stage9::run_stage9(),
        "stage9_1" => stage9_1::run_stage9_1(),
        "stage10" => stage10::run_stage10(),
        "stage10_1" => stage10_1::run_stage10_1(),
        "stage11_0" => stage11_0::run_stage11_0(),
        "stage11_1" => stage11_1::run_stage11_1(),
        "stage11_2" => stage11_2::run_stage11_2(),
        "stage12" => dynamics::run_stage12(),
        "stage12_1" => dynamics::s12_1::run_stage12_1(),
        "stage12_2" => dynamics::s12_2::run_stage12_2(),
        "stage12_3" => dynamics::s12_3::run_stage12_3(),
        "stage12_4" => dynamics::s12_4::run_stage12_4(),
        "stage12_5" => dynamics::s12_5::run_stage12_5(),
        "stage12_6" => dynamics::s12_6::run_stage12_6(),
        "stage12_7" => dynamics::s12_7::run_stage12_7(),
        "behavior" => {
            behavior::run();
            true
        }
        "blind" => {
            blind::run_blind();
            true
        }
        "probes" => {
            probes::run_probes();
            true
        }
        "all" => {
            let v = verify::run_verify();
            let s1 = stage1::run_stage1();
            probes::run_probes();
            let s2 = stage2::run_stage2();
            let s3 = stage3::run_stage3();
            let s4 = stage4::run_stage4();
            let s5 = stage5::run_stage5();
            let s6 = stage6::run_stage6();
            let s7 = stage7::run_stage7();
            let s71 = stage7_1::run_stage7_1();
            let s80 = stage8_0::run_stage8_0();
            let s81 = stage8_1::run_stage8_1();
            let s82 = stage8_2::run_stage8_2();
            let s9 = stage9::run_stage9();
            let s91 = stage9_1::run_stage9_1();
            let s10 = stage10::run_stage10();
            let s101 = stage10_1::run_stage10_1();
            let s110 = stage11_0::run_stage11_0();
            let s111 = stage11_1::run_stage11_1();
            let s112 = stage11_2::run_stage11_2();
            let s12 = dynamics::run_stage12();
            let s121 = dynamics::s12_1::run_stage12_1();
            let s122 = dynamics::s12_2::run_stage12_2();
            let s123 = dynamics::s12_3::run_stage12_3();
            let s124 = dynamics::s12_4::run_stage12_4();
            let s125 = dynamics::s12_5::run_stage12_5();
            let s126 = dynamics::s12_6::run_stage12_6();
            let s127 = dynamics::s12_7::run_stage12_7();
            v && s1
                && s2
                && s3
                && s4
                && s5
                && s6
                && s7
                && s71
                && s80
                && s81
                && s82
                && s9
                && s91
                && s10
                && s101
                && s110
                && s111
                && s112
                && s12
                && s121
                && s122
                && s123
                && s124
                && s125
                && s126
                && s127
        }
        other => {
            eprintln!(
                "Usage: isla-lab [verify|stage1|probes|stage2|stage3|stage4|stage5|stage6|stage7|stage7_1|stage8_0|stage8_1|stage8_2|stage9|stage9_1|stage10|stage10_1|stage11_0|stage11_1|stage11_2|stage12|stage12_1|stage12_2|stage12_3|stage12_4|stage12_5|stage12_6|stage12_7|behavior|blind|all] (got `{other}`)"
            );
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
