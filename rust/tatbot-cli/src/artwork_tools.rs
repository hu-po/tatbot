//! Offline placement, replay and acquisition commands. Keep paths relative to the
//! caller unless the worker needs the checkout as its working directory.
use clap::Parser;

use crate::{
    Ctx, EXIT_USAGE,
    registry::{Plan, Verb},
    verbs::exec_plan,
};

fn parse<T: Parser>(verb: &Verb, args: &[String]) -> Result<T, (i32, String)> {
    T::try_parse_from(
        [verb.noun, verb.verb]
            .into_iter()
            .chain(args.iter().map(String::as_str)),
    )
    .map_err(|e| (EXIT_USAGE, e.to_string()))
}

#[derive(Parser)]
#[command(args_override_self = true, disable_help_subcommand = true)]
enum Inkmap {
    Dev {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 4180, allow_negative_numbers = true)]
        port: i64,
    },
    #[command(group(clap::ArgGroup::new("source").required(true).args(["input", "demo"])))]
    ReplayPrepare {
        #[arg(long)]
        input: Option<String>,
        #[arg(long)]
        demo: bool,
        #[arg(long)]
        output: String,
        #[arg(long, allow_negative_numbers = true)]
        frame_ms: Option<f64>,
    },
    #[command(group(clap::ArgGroup::new("source").required(true).args(["input", "prompt"])))]
    Resolve {
        #[arg(long)]
        input: Option<String>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value = "interactive", value_parser = ["interactive", "seeded-v1"])]
        policy: String,
        #[arg(long, allow_negative_numbers = true)]
        seed: Option<i64>,
    },
}

pub(crate) fn inkmap(
    ctx: &Ctx,
    verb: &Verb,
    args: &[String],
    rest: &[String],
) -> Result<Plan, (i32, String)> {
    let command: Inkmap = parse(verb, args)?;
    match command {
        Inkmap::Dev { host, port } => {
            let mut plan = exec_plan(
                vec![
                    ctx.repo_path("scripts/inkmap_dev.sh"),
                    "--host".into(),
                    host.clone(),
                    "--port".into(),
                    port.to_string(),
                ],
                &[],
                rest,
            )?;
            plan.notes.push(format!("serves http://{host}:{port}/"));
            Ok(plan)
        }
        Inkmap::ReplayPrepare {
            input,
            output,
            frame_ms,
            ..
        } => {
            let mut argv = vec![
                "uv".into(),
                "run".into(),
                "--no-project".into(),
                "--python".into(),
                "3.12".into(),
            ];
            for project in ["python/tatbot_contracts", "python/tatbot_surface"] {
                argv.extend(["--with-editable".into(), ctx.repo_path(project)]);
            }
            argv.extend(["python", "-m", "tatbot_surface.pose_replay"].map(String::from));
            if let Some(path) = input {
                argv.extend(["--input".into(), path]);
            } else {
                argv.push("--demo".into());
            }
            let interval = frame_ms.map_or_else(|| "100".into(), |ms| format!("{ms:?}"));
            argv.extend(["--output".into(), output, "--frame-ms".into(), interval]);
            exec_plan(argv, &[], &[])
        }
        Inkmap::Resolve {
            input,
            prompt,
            policy,
            seed,
        } => {
            let mut argv = vec![
                "node".into(),
                "--experimental-strip-types".into(),
                ctx.repo_path("web/inkmap/tools/resolve.ts"),
            ];
            if let Some(path) = input {
                argv.extend(["--input".into(), path]);
            } else if let Some(text) = prompt {
                argv.extend(["--prompt".into(), text, "--policy".into(), policy]);
                if let Some(seed) = seed {
                    argv.extend(["--seed".into(), seed.to_string()]);
                }
            }
            let mut plan = exec_plan(argv, &[], &[])?;
            plan.cwd = Some(ctx.repo.clone());
            Ok(plan)
        }
    }
}

#[derive(Parser)]
#[command(args_override_self = true, disable_help_subcommand = true)]
enum Drawingbot {
    Generate {
        job: String,
        #[arg(long)]
        out: String,
        #[arg(long)]
        app: String,
    },
    Export {
        recipe: String,
        #[arg(long)]
        out: String,
        #[arg(long)]
        app: String,
        #[arg(long)]
        migrate_runtime: bool,
    },
    Container {
        #[arg(value_parser = ["build", "smoke", "export"])]
        action: String,
        #[arg(long, default_value = "podman", value_parser = ["podman", "docker"])]
        engine: String,
        #[arg(long, default_value = "localhost/tatbot-dbv3:1.6.22")]
        image: String,
        #[arg(long)]
        out: String,
        #[arg(long)]
        app: Option<String>,
        #[arg(long)]
        recipe: Option<String>,
        #[arg(long)]
        state: Option<String>,
        #[arg(long)]
        migrate_runtime: bool,
    },
}

pub(crate) fn drawingbot(ctx: &Ctx, verb: &Verb, args: &[String]) -> Result<Plan, (i32, String)> {
    let command: Drawingbot = parse(verb, args)?;
    let mut argv = vec![ctx.repo_path("scripts/drawingbot.sh")];
    let migrate = match command {
        Drawingbot::Generate { job, out, app } => {
            argv.extend([
                "generate".into(),
                job,
                "--out".into(),
                out,
                "--app".into(),
                app,
            ]);
            false
        }
        Drawingbot::Export {
            recipe,
            out,
            app,
            migrate_runtime,
        } => {
            argv.extend([
                "export".into(),
                recipe,
                "--out".into(),
                out,
                "--app".into(),
                app,
            ]);
            migrate_runtime
        }
        Drawingbot::Container {
            action,
            engine,
            image,
            out,
            app,
            recipe,
            state,
            migrate_runtime,
        } => {
            argv.extend([
                "container".into(),
                action,
                "--engine".into(),
                engine,
                "--image".into(),
                image,
                "--out".into(),
                out,
            ]);
            for (flag, value) in [("--app", app), ("--recipe", recipe), ("--state", state)] {
                if let Some(value) = value.filter(|v| !v.is_empty()) {
                    argv.extend([flag.into(), value]);
                }
            }
            migrate_runtime
        }
    };
    if migrate {
        argv.push("--migrate-runtime".into());
    }
    exec_plan(argv, &[], &[])
}
