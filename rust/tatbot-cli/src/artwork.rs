//! Plan offline compilation directly. The worker owns geometry, units and file formats.
use crate::{Ctx, EXIT_USAGE, registry::Plan, verbs::exec_plan};

pub(crate) fn takes_value(key: &str) -> bool {
    matches!(
        key,
        "--speed"
            | "--inks"
            | "--out"
            | "-o"
            | "--at"
            | "--width"
            | "--site"
            | "--constellation"
            | "--max-segment-s"
            | "--min-stroke-mm"
            | "--max-stroke-mm"
            | "--mark-width-mm"
            | "--join-mm"
            | "--keep-region"
            | "--after"
    )
}

fn validate(args: &[String]) -> Result<(), String> {
    let mut files = 0;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let (key, inline) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(k, v)| (k, Some(v)));
        let value = if takes_value(key) {
            inline
                .or_else(|| {
                    args.next()
                        .map(String::as_str)
                        .filter(|s| !s.starts_with('-') || *s == "-" || s.parse::<f64>().is_ok())
                })
                .ok_or_else(|| format!("{key} requires a value"))?
        } else if matches!(arg.as_str(), "--wiped" | "--allow-borrowed-dip") {
            continue;
        } else if let Some(value) = arg.strip_prefix("-o") {
            value
        } else if arg.starts_with('-') && arg != "-" {
            return Err(format!("ros compile: unrecognized argument {arg}"));
        } else {
            files += 1;
            arg
        };
        if value.trim().is_empty() {
            return Err(format!("{key}: a nonblank value is required"));
        }
    }
    if files == 0 {
        return Err("ros compile requires artwork".into());
    }
    Ok(())
}

pub(crate) fn plan(ctx: &Ctx, args: &[String]) -> Result<Plan, (i32, String)> {
    validate(args).map_err(|msg| (EXIT_USAGE, msg))?;
    let mut argv = vec!["compile".into()];
    if let Some(tool) = &ctx.ee_tool {
        argv.extend(["--ee-tool".into(), tool.clone()]);
    }
    argv.extend_from_slice(args);
    ink_plan(ctx, &argv)
}

pub(crate) fn drawn(ctx: &Ctx, args: &[String]) -> Result<Plan, (i32, String)> {
    match args {
        [run] if !run.starts_with('-') && !run.trim().is_empty() => {
            ink_plan(ctx, &["drawn".into(), run.clone()])
        }
        _ => Err((EXIT_USAGE, "ros drawn takes one run directory".into())),
    }
}

fn ink_plan(ctx: &Ctx, args: &[String]) -> Result<Plan, (i32, String)> {
    let argv = vec![
        ctx.repo_path("scripts/lib/drawing_python.sh"),
        "-m".into(),
        "tatbot_ink".into(),
    ];
    let mut plan = exec_plan(argv, args, &[])?;
    let mut roots = [
        "ros/tatbot_ink",
        "ros/tatbot_motion",
        "ros/tatbot_description",
        "python/tatbot_contracts/src",
    ]
    .map(|rel| ctx.repo.join(rel))
    .to_vec();
    if let Some(paths) = std::env::var_os("PYTHONPATH").filter(|s| !s.is_empty()) {
        roots.extend(std::env::split_paths(&paths));
    }
    let path = std::env::join_paths(roots).map_err(|e| (EXIT_USAGE, e.to_string()))?;
    plan.env
        .insert("PYTHONPATH".into(), path.to_string_lossy().into_owned());
    plan.env.insert(
        "TATBOT_REPO".into(),
        ctx.repo.to_string_lossy().into_owned(),
    );
    Ok(plan)
}
