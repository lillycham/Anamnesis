{
  description = "Anamnesis: experimental test-time fast-weight memory organ grafted into open-weights LMs";

  inputs = {
    # Pinned to the same nixpkgs rev as ~/nixfiles so macOS binary caches hit.
    nixpkgs.url = "github:NixOS/nixpkgs/e2587caef70cea85dd97d7daab492899902dbf5d";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "aarch64-linux" "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          # Use Nix for Python + uv, and install torch/transformers/peft as wheels into .venv:
          # nixpkgs's python312Packages.{torch,scipy,pyarrow,hf-xet} miss the macOS binary cache
          # and would compile PyTorch and Rust/C++ deps from source.
          packages = [
            pkgs.python312
            pkgs.uv
          ];

          shellHook = ''
            if [ ! -d .venv ]; then
              uv venv --python ${pkgs.python312}/bin/python .venv
            fi
            source .venv/bin/activate
            ln -sfn .venv .python-env
          '';
        };
      });
    };
}
