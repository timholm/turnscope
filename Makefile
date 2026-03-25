.PHONY: build test clean

build:
	go build -o bin/turnscope ./...

test:
	go test ./...

clean:
	rm -rf bin/
