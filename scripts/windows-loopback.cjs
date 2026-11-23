// Optional Windows loopback transport for WSL installations with separate localhost routing.
const net = require("node:net");
const { spawn } = require("node:child_process");

const [distro, project, external, internal] = process.argv.slice(2);
const windowsPort = Number(external);
const linuxPort = Number(internal);
if (![windowsPort, linuxPort].every(p => Number.isInteger(p) && p > 0 && p <= 65535)) {
  throw new Error("Invalid port");
}
const wsl = ["-d", distro, "--cd", project, "--exec"];
let service;
const connections = new Set();
const server = net.createServer(socket => {
  const stream = spawn("wsl.exe", [...wsl, "python3", "scripts/wsl_stream.py", internal],
    { windowsHide: true, stdio: ["pipe", "pipe", "ignore"] });
  connections.add(stream);
  stream.on("error", () => socket.destroy());
  stream.stdin.on("error", () => socket.destroy());
  socket.on("error", () => stream.stdin.destroy());
  socket.on("close", () => stream.stdin.end());
  stream.on("close", () => { connections.delete(stream); socket.end(); });
  socket.pipe(stream.stdin);
  stream.stdout.pipe(socket);
});
server.on("error", error => { console.error(error.message); process.exitCode = 1; });
server.listen(windowsPort, "127.0.0.1", () => {
  service = spawn("wsl.exe", [...wsl, "bash", "scripts/start.sh", "--port", internal],
    { windowsHide: true, stdio: "inherit" });
  service.on("error", error => { console.error(error.message); shutdown(1); });
  service.on("exit", code => shutdown(code ?? 1));
  console.log("PersonaLoom  http://127.0.0.1:" + windowsPort);
});
function shutdown(code) {
  server.close();
  for (const child of connections) child.kill();
  if (service && service.exitCode === null && !service.killed) service.kill();
  process.exitCode = code;
}
process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));
