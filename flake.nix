{
  description = "ps4cam: PS4 stereo camera tools, packaged with uv2nix";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    { self, nixpkgs, uv2nix, pyproject-nix, pyproject-build-systems, ... }:
    let
      inherit (nixpkgs) lib;
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
      python = pkgs.python312;

      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };
      overlay = workspace.mkPyprojectOverlay { sourcePreference = "wheel"; };

      # The opencv-python wheel bundles Qt for imshow() but links against
      # system X11/GL/glib libraries, which have to come from nixpkgs.
      pyprojectOverrides = _final: prev: {
        # pyusb looks libusb up with ctypes.util.find_library, which finds
        # nothing on NixOS. Hardcode it, like nixpkgs' own pyusb does.
        pyusb = prev.pyusb.overrideAttrs (old: {
          postInstall = (old.postInstall or "") + ''
            substituteInPlace $out/${python.sitePackages}/usb/libloader.py \
              --replace-fail "lib = locate_library(candidates, find_library)" \
                             "lib = '${pkgs.libusb1}/lib/libusb-1.0.so'"
          '';
        });

        # Open3D (TSDF fusion for `ps4cam scan`): give it the system libs it
        # links, and drop the optional TensorFlow/PyTorch op plugins.
        open3d-cpu = prev.open3d-cpu.overrideAttrs (old: {
          buildInputs = (old.buildInputs or [ ]) ++ (with pkgs; [
            systemdLibs
            libusb1
            libidn2
            libGL
            libx11
          ]);
          postInstall = (old.postInstall or "") + ''
            rm -f $out/${python.sitePackages}/open3d/open3d_{tf,torch}_ops.so
          '';
        });

        # The wheel bundles a viewer binary for FHS systems; `ps4cam slam`
        # uses the nixpkgs viewer (PS4CAM_RERUN) instead, so drop it.
        rerun-sdk = prev.rerun-sdk.overrideAttrs (old: {
          postInstall = (old.postInstall or "") + ''
            rm -f $out/${python.sitePackages}/rerun_cli/rerun
          '';
        });

        opencv-python = prev.opencv-python.overrideAttrs (old: {
          buildInputs = (old.buildInputs or [ ]) ++ (with pkgs; [
            libGL
            glib
            fontconfig
            freetype
            dbus
            libxkbcommon
            libx11
            libxcb
            libxext
            libsm
            libice
            libxcb-image
            libxcb-keysyms
            libxcb-render-util
            libxcb-wm
          ]);
        });
      };

      pythonSet = (pkgs.callPackage pyproject-nix.build.packages {
        inherit python;
      }).overrideScope (lib.composeManyExtensions [
        pyproject-build-systems.overlays.default
        overlay
        pyprojectOverrides
      ]);

      # Editable install of ps4cam for the dev shell, so edits need no rebuild.
      editableSet = pythonSet.overrideScope (lib.composeManyExtensions [
        (workspace.mkEditablePyprojectOverlay { root = "$REPO_ROOT"; })
        (final: prev: {
          ps4cam = prev.ps4cam.overrideAttrs (old: {
            nativeBuildInputs = old.nativeBuildInputs
              ++ final.resolveBuildSystem { editables = [ ]; };
          });
        })
      ]);
    in {
      packages.x86_64-linux.default = pkgs.symlinkJoin {
        name = "ps4cam";
        paths = [ (pythonSet.mkVirtualEnv "ps4cam-env" workspace.deps.default) ];
        nativeBuildInputs = [ pkgs.makeWrapper ];
        postBuild = ''
          wrapProgram $out/bin/ps4cam --set-default PS4CAM_RERUN ${pkgs.rerun}/bin/rerun
        '';
      };

      apps.x86_64-linux.default = {
        type = "app";
        program = "${self.packages.x86_64-linux.default}/bin/ps4cam";
      };

      devShells.x86_64-linux.default = pkgs.mkShell {
        packages = [
          (editableSet.mkVirtualEnv "ps4cam-dev-env" workspace.deps.all)
          pkgs.uv
          pkgs.v4l-utils
        ];
        env = {
          UV_NO_SYNC = "1";
          UV_PYTHON = python.interpreter;
          UV_PYTHON_DOWNLOADS = "never";
          PS4CAM_RERUN = "${pkgs.rerun}/bin/rerun";
        };
        shellHook = ''
          unset PYTHONPATH
          export REPO_ROOT=$(git rev-parse --show-toplevel)
        '';
      };
    };
}
