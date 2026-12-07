"""The fleet viewer's recording names, fixed blueprint and data-only RRD import."""
import sys
from pathlib import Path

import pytest

# One vector for both twins: rerun_viewer::recording_name holds the same cases.
NAME_VECTOR = [
    ('live-cameras', 'Rig preview'),
    ('cockpit-20260917T201500Z', 'Cockpit 20:15'),
    ('sweep-20260917_150212', 'Sweep 15:02'),
    ('record-20260917-150212', 'Record 15:02'),
    ('draw-20260917T174304Z-arm-7e3c', 'Draw 17:43'),
    ('replay-flight_12-20260917T174304Z', 'Replay flight_12 17:43'),
    ('draw-shadow-squiggle_v3', 'Draw shadow squiggle_v3'),
    ('20260917T174304Z-arm-7e3c', None),
    ('part-1234567890123456', 'Part 1234567890123456'),
    ('x20260917T174304Z', 'X20260917T174304Z'),
    ('', None),
    (None, None),
]


@pytest.mark.parametrize(('recording_id', 'expected'), NAME_VECTOR)
def test_sources_are_named_from_their_id_and_run_ids_are_left_to_the_session(recording_id, expected):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
    import tatbot_rerun as tr
    assert tr.recording_name(recording_id) == expected
    assert tr.STANDING_RECORDING == 'live-cameras'
    minted = tr.recording_id('cockpit')
    assert tr.recording_name(minted).startswith('Cockpit ') and minted.endswith('Z')


def test_rrd_import_is_data_only_before_it_reaches_the_fleet():
    repo = Path(__file__).resolve().parents[2]
    launcher = (repo / 'scripts/viewer.sh').read_text()
    assert 'sanitize-rrd --input "$target"' in launcher
    assert 'rrd verify "$import_tmp/data-only.rrd"' in launcher
    assert 'forward_file(path, proxy, rid)' in launcher
    forward = (repo / 'scripts/lib/tatbot_rerun.py').read_text().split('def forward_file', 1)[1].split('\ndef ', 1)[0]
    assert 'rr.log_file_from_path(str(path))' in forward
    assert 'rr.send_recording_name(recording_name(recording_id))' in forward


SESSION = Path(__file__).resolve().parents[2] / 'scripts/vision/rerun_session.sh'


def _session(script, env=None, path_dir=None):
    import os
    import subprocess
    full = {**os.environ, **(env or {})}
    if path_dir is not None:
        full['PATH'] = f"{path_dir}:{full['PATH']}"
    return subprocess.run(['bash', '-c', f'source "{SESSION}"; {script}'], capture_output=True, text=True,
                          timeout=30, env=full)


def _fake(directory, name, body):
    path = directory / name
    path.write_text('#!/usr/bin/env bash\n' + body + '\n')
    path.chmod(0o755)
    return path


def test_install_refuses_with_3_unless_rerun_reports_the_fleet_pin(tmp_path):
    for version, code in (('0.36.0', 0), ('0.35.1', 3)):
        rerun = _fake(tmp_path, f'rerun-{version}', f'echo "rerun-cli {version} (native_viewer) aarch64"')
        r = _session('rerun_session::require_pin', {'RERUN_BIN': str(rerun)})
        assert r.returncode == code
    r = _session('rerun_session::require_pin', {'RERUN_BIN': str(tmp_path / 'absent')})
    assert r.returncode == 3 and "uv tool install 'rerun-sdk==0.36.0'" in r.stderr


def test_sysmon_runs_on_the_python_of_the_pinned_rerun_tool(tmp_path):
    venv = tmp_path / 'tools/rerun-sdk/bin'
    venv.mkdir(parents=True)
    _fake(venv, 'rerun', 'exit 0')
    _fake(venv, 'python', 'exit 0')
    (tmp_path / 'rerun').symlink_to(venv / 'rerun')
    r = _session('rerun_session::sdk_python', {'RERUN_BIN': str(tmp_path / 'rerun')})
    assert r.returncode == 0 and r.stdout.strip() == str(venv / 'python')
    assert _session('rerun_session::sdk_python', {'RERUN_BIN': str(tmp_path / 'absent')}).returncode == 1


def test_status_names_the_web_viewer_on_the_standing_proxy():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
    from tatbot_cli import nodes
    repo = Path(__file__).resolve().parents[2]
    server = nodes.rerun_server(nodes.load(repo))
    r = _session('rerun_session::web_url')
    if server is None:
        assert r.returncode == 1
        return
    lan = server[1]
    assert r.stdout.strip() == f'http://{lan}:9090/?url=rerun%2Bhttp%3A%2F%2F{lan}%3A9876%2Fproxy'


def test_open_starts_one_transient_window_unit_and_leaves_a_running_one_alone(tmp_path):
    calls = tmp_path / 'systemd-run.argv'
    stopped = tmp_path / 'stopped'
    killed = tmp_path / 'pkill.argv'
    _fake(tmp_path, 'systemctl', 'case "$*" in\n'
                                 '  "--user show-environment") echo DISPLAY=:7 ;;\n'
                                 f'  "--user is-active --quiet "*) [ -e "{stopped}" ] && exit 3; exit "${{FAKE_ACTIVE:-3}}" ;;\n'
                                 f'  "--user stop "*) echo "$@" > "{stopped}" ;;\n'
                                 'esac\nexit 0')
    _fake(tmp_path, 'systemd-run', f'printf "%s\\n" "$@" > "{calls}"')
    _fake(tmp_path, 'pgrep', 'exit 1')
    _fake(tmp_path, 'pkill', f'printf "%s\\n" "$@" > "{killed}"')
    env = {'WAYLAND_DISPLAY': 'wayland-test', 'RERUN_BIN': '/opt/rerun', 'RERUN_RUNTIME_DIR': str(tmp_path / 'rt')}
    r = _session('rerun_session::open_window 4GB rerun+http://192.0.2.7:9876/proxy', env, tmp_path)
    assert r.returncode == 0, r.stderr
    assert not killed.exists()
    argv = calls.read_text().splitlines()
    assert argv[:5] == ['--user', '--quiet', '--collect', '--unit', 'tatbot-viewer-window']
    assert argv[5:9] == ['-p', 'MemoryMax=5120M', '-p', 'OOMPolicy=continue']  # a kill at the cap keeps the loop
    assert '--setenv=WAYLAND_DISPLAY=wayland-test' in argv
    assert '--setenv=RERUN_BIN=/opt/rerun' in argv  # the unit runs the binary this shell resolved
    viewer = str(SESSION.parents[1] / 'viewer.sh')
    assert argv[argv.index(viewer):] == [viewer, 'window', '--connect', 'rerun+http://192.0.2.7:9876/proxy',
                                         '--memory-limit', '4GB']
    calls.unlink()
    again = _session('rerun_session::open_window 4GB rerun+http://192.0.2.7:9876/proxy',
                     {**env, 'FAKE_ACTIVE': '0'}, tmp_path)
    assert again.returncode == 0 and not calls.exists() and 'already runs' in again.stderr
    restarted = _session('rerun_session::open_window 4GB rerun+http://192.0.2.7:9876/proxy restart',
                         {**env, 'FAKE_ACTIVE': '0'}, tmp_path)
    assert restarted.returncode == 0 and calls.exists() and killed.exists(), restarted.stderr  # closed, then opened again
    assert stopped.read_text().split() == ['--user', 'stop', 'tatbot-viewer-window']
    assert _session('rerun_session::open_window 50% x', env, tmp_path).returncode == 2


def test_every_rerun_session_helper_a_tracked_script_calls_is_defined():
    """4485e2ff2 removed view_file while the operator shell's `rerun` wrapper still called it: a sourced script
    fails only when someone types the command."""
    import re
    import subprocess
    repo = SESSION.parents[2]
    files = subprocess.run(['git', 'ls-files', '*.sh', '*.bash'], cwd=repo, capture_output=True, text=True,
                           check=True).stdout.split()
    defined = set(re.findall(r'^(rerun_session::\w+)\(\)', SESSION.read_text(), re.M))
    called = {(name, rel) for rel in files for name in re.findall(r'rerun_session::\w+', (repo / rel).read_text())}
    assert sorted(c for c in called if c[0] not in defined) == []


def test_the_operator_shell_rerun_opens_a_file_capped_and_maximized(tmp_path):
    import os
    import subprocess
    got, asked = tmp_path / 'rerun.argv', tmp_path / 'x11_window.argv'
    rerun_bin = _fake(tmp_path, 'rerun-bin', f'printf "%s\\n" "$@" > "{got}"')
    _fake(tmp_path, 'python3', f'printf "%s\\n" "$@" > "{asked}"')
    _fake(tmp_path, 'systemctl', 'exit 0')
    wrapper = SESSION.parents[1] / 'rerun_maximized.bash'
    env = {**os.environ, 'PATH': f"{tmp_path}:{os.environ['PATH']}", 'RERUN_BIN': str(rerun_bin), 'DISPLAY': ':7',
           'WAYLAND_DISPLAY': '', 'VIEWER_MEMORY_LIMIT': '2GB', 'TATBOT_REPO': str(SESSION.parents[2])}
    r = subprocess.run(['bash', '-c', f'source "{wrapper}"; rerun session.rrd --some-flag; wait'],
                       capture_output=True, text=True, timeout=30, env=env)
    assert r.returncode == 0, r.stderr
    assert got.read_text().split() == ['--memory-limit', '2GB', 'session.rrd', '--some-flag']
    assert asked.read_text().split()[1:] == ['rerun', 'maximized']


def test_open_fullscreen_also_puts_a_running_window_in_that_state_and_a_plain_open_leaves_it(tmp_path):
    asked = tmp_path / 'x11_window.argv'
    _fake(tmp_path, 'systemctl', 'exit 0')  # the window unit runs
    _fake(tmp_path, 'systemd-run', 'exit 0')  # a host without it (a CI container) opens no unit
    _fake(tmp_path, 'python3', f'printf "%s\\n" "$@" > "{asked}"')
    env = {'DISPLAY': ':7', 'WAYLAND_DISPLAY': '', 'RERUN_RUNTIME_DIR': str(tmp_path / 'rt')}
    for state, called in (('maximized', False), ('fullscreen', True)):
        r = _session(f'rerun_session::open_window 4GB rerun+http://192.0.2.7:9876/proxy "" {state}', env, tmp_path)
        assert r.returncode == 0 and 'already runs' in r.stderr and asked.exists() == called, r.stderr
    assert asked.read_text().split()[1:] == ['rerun', 'fullscreen', '--take-focus']
    asked.unlink()
    r = _session('rerun_session::window_state fullscreen', {**env, 'WAYLAND_DISPLAY': 'wayland-0'}, tmp_path)
    assert r.returncode == 0 and not asked.exists()  # a Wayland session has no X11 window manager to ask


def test_status_names_what_the_window_dials_and_when_a_restart_would_move_it():
    import subprocess
    window = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)',
                               '--connect', 'rerun+http://192.0.2.30:9876/proxy'])
    try:
        moved = _session(f'rerun_session::_window_dials {window.pid} rerun+http://198.51.100.2:9876/proxy')
        same = _session(f'rerun_session::_window_dials {window.pid} rerun+http://192.0.2.30:9876/proxy')
    finally:
        window.kill()
        window.wait()
    assert moved.stdout.splitlines()[0].startswith('        dials rerun+http://192.0.2.30:9876/proxy (')
    assert moved.stdout.splitlines()[1] == '        not the fleet path above: tatbot viewer open --restart moves it'
    assert len(same.stdout.splitlines()) == 1
    assert _session('rerun_session::_window_dials 999999999 x').stdout == ''  # no such process: nothing


def test_a_restart_waits_for_the_stopped_window_unit_to_unload(tmp_path):
    """2026-10-19: `viewer open --restart` stopped the window, systemd-run refused the name the stopped transient
    unit still held, and the station was left with no window."""
    loads = tmp_path / 'loads'
    loads.write_text('3')   # the stopped unit stays loaded for three more queries
    _fake(tmp_path, 'systemctl', 'case "$*" in\n'
                                 '  *"show -p LoadState"*) n=$(cat ' + str(loads) + '); '
                                 'if [ "$n" -gt 0 ]; then echo $((n-1)) > ' + str(loads) + '; echo loaded; '
                                 'else echo not-found; fi ;;\n'
                                 'esac\nexit 0')
    _fake(tmp_path, 'pgrep', 'exit 1')
    _fake(tmp_path, 'pkill', 'exit 0')
    r = _session('rerun_session::close_window', {'RERUN_RUNTIME_DIR': str(tmp_path / 'rt')}, tmp_path)
    assert r.returncode == 0 and loads.read_text().strip() == '0', r.stderr


def _keep_window(tmp_path, args, rerun_body, ss_body='echo connected'):
    """Exercise up to two real launches. Desk windows end the loop, demo pages request a third launch."""
    rerun = _fake(tmp_path, 'fake-rerun', 'echo $$ >> starts\n' + rerun_body)
    _fake(tmp_path, 'ss', 'printf "%s\\n" "$@" > ss.argv\n' + ss_body)
    script = f'''cd "${{RERUN_BIN%/*}}" || exit 1
        unset SECONDS  # in bash this detaches SECONDS from the wall clock
        SECONDS=0
        sleep() {{ (( SECONDS += $1 )); }}
        opened=0
        rerun_session::reachable() {{
            if [[ ${{FUNCNAME[1]}} == rerun_session::keep_window ]]; then
                wait  # between launches, finish recording the previous window_state
                (( opened++ < 2 )) || exit 77
            fi
            return 0
        }}
        rerun_session::window_state() {{ echo "$*" >> states; }}
        trap 'wait' EXIT
        rerun_session::keep_window {args}
    '''
    env = {'RERUN_BIN': str(rerun), 'WINDOW_CHECK_S': '1', 'WINDOW_LOST_S': '2'}
    r = _session(script, env, tmp_path)
    assert r.returncode == (77 if '--fullscreen' in args.split() else 0), r.stdout + r.stderr
    starts = (tmp_path / 'starts').read_text().splitlines()
    states = (tmp_path / 'states').read_text().splitlines()
    return r.stdout, starts, states


def test_a_window_off_its_hub_is_closed_whole_and_reopened_behind_the_focus(tmp_path):
    """2026-11-08: a hub restart left the station's window on stale data, then closed, for 18 h. The `rerun` entry
    point waits on the native viewer. The mock child inherits its wrapper's lock so the next launch detects either survivor."""
    output, starts, states = _keep_window(
        tmp_path, '--connect rerun+http://192.0.2.7:9876/proxy --memory-limit 4GB',
        '''exec 9>native-window.lock
           flock -n 9; echo $? >> lock-results
           if [[ ! -e disconnected ]]; then
               # The child holds the lock and reads until signalled or the wrapper closes its pipe.
               exec 8> >(read -r -t 30)
               native=$!
               trap 'exec 8>&-' TERM
               echo $$ > disconnected
               while kill -0 "$native" 2>/dev/null; do sleep 0.01; done
               wait "$native"; echo $? > native-status
           fi''',
        '''if [[ -s disconnected ]] && kill -0 "$(< disconnected)" 2>/dev/null; then
               echo miss >> probes
           else
               echo connected
           fi''')
    assert len(starts) == 2 and states == ['maximized ', 'maximized behind'], output
    assert output.count('window: off the hub at rerun+http://192.0.2.7:9876/proxy for 2 s') == 1
    assert 'window: closed (exit 0)' in output
    assert (tmp_path / 'probes').read_text().splitlines() == ['miss'] * 3
    assert (tmp_path / 'native-status').read_text().strip() == '143', 'the group signal must reach the native viewer'
    assert (tmp_path / 'lock-results').read_text().splitlines() == ['0', '0'], 'the replacement must acquire the lock'
    ss_argv = (tmp_path / 'ss.argv').read_text().splitlines()
    assert ss_argv[ss_argv.index('cgroup') + 2:] == ['dst', '192.0.2.7:9876']


def test_a_window_on_its_hub_is_left_alone(tmp_path):
    output, starts, states = _keep_window(
        tmp_path, '--connect rerun+http://192.0.2.7:9876/proxy',
        'supervisor=$PPID; until [[ -e checked ]] || ! kill -0 "$supervisor"; do sleep 0.01; done',
        '''echo probe >> probes
           if (( $(wc -l < probes) == 4 )); then touch checked; fi
           echo connected''')
    assert len(starts) == 1 and states == ['maximized '], output
    assert 'off the hub' not in output and 'window: closed (exit 0)' in output


def test_a_closed_window_stays_closed_except_the_demo_page(tmp_path):
    args = '--connect rerun+http://192.0.2.7:9876/proxy'
    output, starts, _ = _keep_window(tmp_path, args, 'exit 0')
    assert len(starts) == 1 and 'window: closed (exit 0)' in output, output

    demo = tmp_path / 'demo'
    demo.mkdir()
    output, starts, states = _keep_window(demo, args + ' --fullscreen', 'exit 0')
    assert len(starts) == 2 and 'the demo page ended (exit 0); opening it again' in output, output
    assert states == ['fullscreen ', 'fullscreen behind']


def test_a_demo_page_killed_at_its_memory_cap_comes_back(tmp_path):
    """2026-11-17/18: the station's demo page was killed at its unit's MemoryMax twice and stayed dark; with the
    unit's OOMPolicy=continue the loop sees a SIGKILL like any other end and opens the page again."""
    output, starts, _ = _keep_window(tmp_path, '--connect rerun+http://192.0.2.7:9876/proxy --fullscreen',
                                     'kill -9 $$')
    assert len(starts) == 2 and 'the demo page ended (exit 137); opening it again' in output, output


@pytest.mark.parametrize('args', ['', '--connect', '--memory-limit 4GB', '--connect x --restart'])
def test_the_window_loop_refuses_what_it_does_not_take(args):
    assert _session(f'rerun_session::keep_window {args}').returncode == 2


class _FakeDisplay:
    """A window manager with a terminal (1) in front and the viewer (2) mapped behind it."""

    def __init__(self):
        self.front, self.asked = 1, []

    def clients(self):
        return [1, 2]

    def active(self):
        return self.front

    def wm_class(self, window):
        return ['rerun'] if window == 2 else ['gnome-terminal']

    def atom(self, name):
        return hash(name)

    def states(self, window):
        return {self.atom('_NET_WM_STATE_FULLSCREEN')} if ('state', window) in self.asked else set()

    def ask(self, window, message, *data):
        self.asked.append(('front' if message == '_NET_ACTIVE_WINDOW' else 'state', window))
        if message == '_NET_ACTIVE_WINDOW':
            self.front = window


def test_the_fullscreen_page_takes_the_front_and_a_reopened_desk_window_gives_it_back(monkeypatch):
    monkeypatch.syspath_prepend(str(SESSION.parents[1] / 'lib'))
    import x11_window
    monkeypatch.setattr(x11_window.time, 'sleep', lambda _s: None)
    page = _FakeDisplay()
    assert x11_window.run(page, 'rerun', 'fullscreen', 'take', 1.0) == 0
    assert page.front == 2 and page.asked == [('state', 2), ('front', 2)]
    assert x11_window.run(page, 'rerun', 'fullscreen', 'take', 1.0) == 0
    assert page.asked == [('state', 2), ('front', 2)]  # in the state and in front: nothing more is asked
    desk = _FakeDisplay()
    desk.front = 2  # the window manager focused the window as it mapped
    desk.active = lambda: 1 if not desk.asked else desk.front  # ...after this read who had it
    assert x11_window.run(desk, 'rerun', 'fullscreen', 'keep', 1.0) == 0
    assert desk.asked == [('state', 2), ('front', 1)]


def test_newest_rotor_temps_rejects_zero_record_size_and_unterminated_header(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SESSION.parents[1] / 'lib'))
    import struct

    import tatbot_sysmon

    zero = tmp_path / 'zero-flight.bin'
    zero.write_bytes(b'tatbot-flight 2 xarm realtime0=1700000000.0 0\n' + b'\x00' * 512)
    assert tatbot_sysmon.newest_rotor_temps(zero) is None

    partial = tmp_path / 'partial-flight.bin'
    partial.write_bytes(b'tatbot-flight 2 xarm realtime0=1700000000.0 256')
    assert tatbot_sysmon.newest_rotor_temps(partial) is None

    valid = tmp_path / 'valid-flight.bin'
    size = tatbot_sysmon.ROTOR_TEMP_AT + 28
    payload = b'\x00' * tatbot_sysmon.ROTOR_TEMP_AT + struct.pack('<7f', 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0)
    valid.write_bytes(f'tatbot-flight 2 xarm realtime0=1700000000.0 {size}\n'.encode() + payload)
    assert tatbot_sysmon.newest_rotor_temps(valid) == [31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0]
